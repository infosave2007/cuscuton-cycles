#!/usr/bin/env python3
"""V8: strong screening today, crossing of w=-1, comparison with data, relic gravitons and phi quanta.

1. Effective dark energy for x_s near today's density: late-time solution, and the
   same parameters in a complete V4/V7 cycle.
2. Growth of matter, curvature through the cycle and low CMB multipoles there.
3. Gravitons and quanta of phi made by contraction, bounce and kination, from mode
   functions on V4. This replaces the postulated spectrum used for the V4 reheating bounds.
4. Recorded fits to Planck 2018, DESI DR2 and four supernova samples.
5. Conditional refit of a lower-energy cycle with all three radiation charges.

Scope: section 4 reads data/v8_likelihood_fits.json. Those fits need CAMB and external
data, and are produced separately by likelihood/fit_v8.py. c_de and x_s are fitted;
the value of x_s is not explained. CAMB used PPF dark-energy perturbations, not the
cuscuton equations.
"""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp, trapezoid
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.stats import chi2, norm

import research_lqc_cuscuton_cyclic_attractor as v1
import research_lqc_cuscuton_v4_hot_big_bang as v4
import research_lqc_cuscuton_v6_full_cycle as v6
import research_lqc_cuscuton_v7_origin_structure as v7
from cuscuton_common import (
    cuscuton_frame_norm,
    cuscuton_frame_rates,
    cuscuton_frame_to_comoving,
    require,
    resolve_input_json,
    resolve_out_json,
)


OUT_JSON = Path(__file__).with_name("research_lqc_cuscuton_v8_data_comparison.json")
V4_JSON = Path(__file__).with_name("research_lqc_cuscuton_v4_hot_big_bang.json")
FITS_JSON = Path(__file__).parent / "data" / "v8_likelihood_fits.json"
PHI_FREEZE = 23.64604833  # frozen field in the settled V4 cycle; checked in section 1
OMEGA_R_H2 = 4.18e-5
BENCHMARK = {"omega_m": 0.31, "h": 0.677, "c_de": 1.3, "x_s_over_x0": 1e-3}
REDSHIFTS = (0.0, 0.2, 0.4, 0.6, 1.0, 1.5, 2.0)
HUBBLE_GYR = 977.792
N_EFF_STANDARD = 3.044
N_EFF_ACT = (2.86, 0.13)  # P-ACT-LB, arXiv:2503.14454; mean + 2 sigma is a project cut
DNEFF_CAP_V4 = 0.3
PROJECT_CUT = N_EFF_ACT[0] + 2 * N_EFF_ACT[1] - N_EFF_STANDARD

# Pre-E5 imports used by external analyses; V7 owns the shared implementation.
DNEFF_PER_RATIO = v7.DNEFF_PER_RATIO
radiation_charge = v7.radiation_charge
GRAVITON_DEPTH = v7.QUANTA_DEPTH
graviton_number = v7.wave_number
graviton_number_direct = v7.wave_number_direct


# ---------------------------------------------------------------------------
# 1. Effective dark energy
# ---------------------------------------------------------------------------
def solve_hubble(source: float, kinetic: float, s: float, delta0: float) -> float:
    """Solve (1-q'^2/6) x + 2 delta0 s (1-exp(-x/s)) = source, densities in units of x_0."""
    q = 1 - kinetic
    x = source / q
    for _ in range(80):
        e = math.exp(-x / s) if x < 700 * s else 0.0
        step = (q * x + 2 * delta0 * s * (1 - e) - source) / (q + 2 * delta0 * e)
        x = max(x - step, 1e-9)
        if abs(step) < 1e-13 * x:
            return x
    raise ArithmeticError(f"Friedmann inversion failed: {source}, {kinetic}, {s}, {delta0}")


def late_universe(omega_m: float, h: float, c_de: float, s: float, delta0: float = 1.0, *,
                  phi_freeze: float = PHI_FREEZE, omega_r_h2: float = OMEGA_R_H2) -> dict:
    """Field released from rest at phi_freeze, N=ln a from -7 to 0; V_DE fixed by 3H^2(0)=x_0.

    rho_de is what a standard Friedmann equation would infer: 3H^2 minus matter and radiation.
    """
    omega_r = omega_r_h2 / h**2
    shape = v4.make_periodic_hbb_potential(V_DE=1.0, c_de=c_de)

    def fluids(N):
        return omega_m * np.exp(-3 * N) + omega_r * np.exp(-4 * N)

    def run(log_v, dense=False):
        amplitude = math.exp(log_v)

        def rhs(N, y):
            V, Vp = (amplitude * p for p in shape(y[0]))
            x = solve_hubble(fluids(N) + V, y[1]**2 / 6, s, delta0)
            e = math.exp(-x / s) if x < 700 * s else 0.0
            P3 = 3 * omega_m * math.exp(-3 * N) + 4 * omega_r * math.exp(-4 * N) + y[1]**2 * x
            return [y[1], -(3 - 0.5 * P3 / (x * (1 + 2 * delta0 * e))) * y[1] - 3 * Vp / x]

        sol = solve_ivp(rhs, (-7, 0), [phi_freeze, 0], rtol=1e-8, atol=1e-11, dense_output=dense)
        p, q = sol.y[:, -1]
        if dense:
            return sol.sol
        return solve_hubble(fluids(0.0) + amplitude * shape(p)[0], q * q / 6, s, delta0) - 1

    centre = math.log(1 - omega_m + 2 * delta0 * s) - math.log(shape(phi_freeze)[0])
    log_v = brentq(run, centre - 2.5, centre + 1.2, xtol=1e-9)
    sol, N = run(log_v, True), np.linspace(-7, 0, 901)
    amplitude, y = math.exp(log_v), sol(N)
    x = np.array([solve_hubble(fluids(n) + amplitude * shape(p)[0], q * q / 6, s, delta0) for n, p, q in zip(N, *y)])
    rho_de = x - fluids(N)
    return {"N": N, "x": x, "rho_de": rho_de, "V_DE_over_x0": amplitude, "omega_r": omega_r,
            "w": -1 - CubicSpline(N, rho_de)(N, 1) / (3 * rho_de)}


def today_x(h: float) -> float:
    """3H_0^2 in units of rho_c."""
    H0 = h / 2997.92458 / v7.GEV_IN_INV_MPC
    return 3 * H0**2 * v6.M_PL_GEV**2 / v4.E_B_BENCH_GEV**4


@contextmanager
def variant(params: dict):
    """Complete-cycle background with the V4 potential slope, amplitude and matter source replaced.

    V6 and V7 read the potential and f_mat from module globals; both are restored on exit.
    """
    late = late_universe(params["omega_m"], params["h"], params["c_de"], params["x_s_over_x0"])
    x0 = today_x(params["h"])
    saved = v6.POTENTIAL, v4.F_MAT_BENCH
    try:
        v6.POTENTIAL = v4.make_periodic_hbb_potential(V_DE=late["V_DE_over_x0"] * x0, c_de=params["c_de"])
        ref = {"x_s": params["x_s_over_x0"] * x0, "phi": v6.reference_cycle()["phi"], "k0": 1.0}
        model = v7.Background(ref)
        for _ in range(3):
            start, _ = model.leave_bounce()
            y, points = model.run(start, "density", lambda _s, b: math.log(3 * b["H"]**2 / x0), -1)
            b = model.background(y, "density")
            ratio = params["omega_m"] / late["omega_r"]**0.75
            error = (b["rm"] / x0) / (b["rr"] / x0)**0.75 / ratio
            v4.F_MAT_BENCH /= error
            model.f_mat = v4.F_MAT_BENCH
        require(abs(error - 1) < 1e-5, f"Matter source did not converge: {error}")
        ref.update(N_today=float(y[5]), k0=math.sqrt(x0 / 3) * math.exp(y[5]))
        yield {"ref": ref, "model": model, "points": points, "today": y, "x0": x0, "late": late}
    finally:
        v6.POTENTIAL, v4.F_MAT_BENCH = saved


def effective_w(case: dict) -> CubicSpline:
    """w(N-N_today) of the inferred dark energy along the complete cycle."""
    N_today = case["ref"]["N_today"]
    rows = []
    for p in case["points"]:
        if p[5] > N_today - 2.5:
            b = case["model"].background(p, "density")
            rows.append((p[5] - N_today, 3 * b["H"]**2 - b["rr"] - b["rm"]))
    N, rho = np.array(rows).T
    rho = rho / case["x0"]
    return CubicSpline(N, -1 - CubicSpline(N, rho)(N, 1) / (3 * rho))


def crossing(w: CubicSpline) -> float | None:
    """Most recent redshift with w=-1."""
    N = np.linspace(0, -1.0, 400)
    below = np.nonzero(w(N) < -1)[0]
    if len(below) == 0:
        return None
    i = int(below[0])
    require(i > 0, "w<-1 today")
    return math.expm1(-brentq(lambda n: float(w(n)) + 1, N[i], N[i - 1]))


def section1_dark_energy(cases: dict[str, dict]) -> dict:
    rows = []
    for name, params in cases.items():
        with variant(params) as case:
            ref, model, late = case["ref"], case["model"], case["late"]
            b = model.background(case["today"], "density")
            w = effective_w(case)
            N = np.array([-math.log1p(z) for z in REDSHIFTS])
            values = w(N)
            spread = float(np.max(np.abs(values - CubicSpline(late["N"], late["w"])(N))))
            # The early dark-energy fraction is tiny, so w(z) is compared only up to z=2.
            require(spread < 0.02, f"{name}: late solver and full cycle differ in w by {spread}")
            require(abs(b["rm"] / case["x0"] / params["omega_m"] - 1) < 1e-3, f"{name}: matter density")
            frozen = next(p[0] for p in case["points"] if p[5] > 30)
            require(abs(frozen - PHI_FREEZE) < 1e-4, f"{name}: frozen field {frozen}")
            trace, end = model.full()
            phase = end[0] % v7.PERIOD
            require(abs(phase - ref["phi"]) < v4.RETURN_PHASE_TOL, f"{name}: cycle phase {phase}")
            future = np.array([p[:2] for br, sg, p in trace if sg > 0 and br != "bounce" and p[5] >= ref["N_today"]
                               and (br == "density" or p[4] > 0)])
            time = float(np.sum(2 * np.diff(future[:, 0]) / (future[1:, 1] + future[:-1, 1])))
            rows.append({
                "case": name, **params,
                "V_DE_over_rho_c": late["V_DE_over_x0"] * case["x0"], "f_mat": v4.F_MAT_BENCH,
                "redshifts": list(REDSHIFTS), "w": [float(q) for q in values],
                "max_w_difference_full_cycle_vs_late_solver_below": 0.02,
                "z_crossing": crossing(w),
                "response_d3H2_drho_today": 1 / (1 + 2 * math.exp(-1 / params["x_s_over_x0"])),
                "N_today": ref["N_today"], "dN_total": float(end[5]),
                "bounce_phase_returns_within": v4.RETURN_PHASE_TOL,
                "Gyr_from_today_to_turnaround": time * math.sqrt(case["x0"] / 3) * HUBBLE_GYR / (100 * params["h"]),
            })
    by = {r["case"]: r for r in rows}
    require(by["benchmark"]["z_crossing"] is None, "The V4 benchmark should not cross w=-1")
    require(all(r["z_crossing"] is not None for r in rows if r["case"] != "benchmark"), "Expected a crossing")
    return {
        "identity": "rho_de_eff = phidot^2/2 + V - 2 delta0 x_s (1-exp(-x/x_s)), x=3H^2 at x<<1",
        "rows": rows,
        "note": ("rho + p of every component except the cuscuton is positive; w<-1 is the equation of state inferred with a standard "
                 "Friedmann equation. The last term shrinks as H falls, so rho_de_eff can grow."),
    }


# ---------------------------------------------------------------------------
# 2. Perturbations with strong screening
# ---------------------------------------------------------------------------
def growth_ratio(case: dict, m: float, z: float = 3.0) -> dict:
    """Matter growth from redshift z to today: V6 system against Newtonian growth with constant G.

    The Newtonian equation uses the actual H(N). V7's Collapse assumes 3H^2=rho and is not valid here.
    """
    ref, rows = case["ref"], []
    for p in case["points"]:
        if p[5] > ref["N_today"] - 8:
            b = case["model"].background(p, "density")
            rows.append((p[5] - ref["N_today"], b["rm"] / b["H"]**2, -b["Hdot"] / b["H"]**2))
    N, source, slow = (np.array(c) for c in zip(*rows))
    source, slow = CubicSpline(N, source), CubicSpline(N, slow)
    start, end = -7.0, -math.log1p(z)
    sol = solve_ivp(lambda n, y: [y[1], -(2 - slow(n)) * y[1] + 0.5 * source(n) * y[0]], (start, 0), [1, 1],
                    t_eval=[end, 0.0], rtol=1e-9, atol=1e-12)
    contrast = [v7.matter_transfer({**ref, "N_today": ref["N_today"] + n}, np.array([m]))[0] for n in (end, 0.0)]
    return {"k_over_k0": m, "growth_V6": float(contrast[1] / contrast[0]), "growth_constant_G": float(sol.y[0, 1] / sol.y[0, 0])}


def section2_perturbations(cases: dict[str, dict]) -> dict:
    rows = []
    for name, params in cases.items():
        with variant(params) as case:
            ref = case["ref"]
            growth = [growth_ratio(case, m) for m in (3.0, 30.0, 300.0)]
            small = growth[-1]
            require(abs(small["growth_V6"] / small["growth_constant_G"] - 1) < 5e-3, f"{name}: growth {small}")
            curvature = []
            for m in (0.01, 1.0, 100.0):
                model = v6.FullCycle(m * ref["k0"], ref["x_s"])
                samples = {"today": ref["N_today"]}
                _, steps = model.cycle(model.start(ref["phi"]), samples=samples)
                require(max(max(r["ham"], r["mom"]) for r in steps) < 1e-6, f"{name}: constraint violation")
                peak = max(abs(float(r["zeta"][0])) for r in steps)
                require(peak < 1.01, f"{name}: curvature amplified to {peak}")
                curvature.append({"k_over_k0": m, "zeta_today": float(samples["today"]["zeta"][0]),
                                  "zeta_next_bounce": float(steps[-1]["zeta"][0]), "max_abs_zeta": peak})
            low = v7.low_multipoles(ref, {"k0_inv_Mpc": params["h"] / 2997.92458})
            rows.append({
                "case": name, "growth_z3_to_0": growth, "curvature": curvature,
                "low_multipoles": [{n: r[n] for n in ("ell", "D_adiabatic_muK2", "D_modulated_muK2")}
                                   for r in low["multipoles"]],
                "delta_chi2_V7_modulation_minus_adiabatic": low["delta_chi2_modulated_minus_adiabatic"],
            })
    return {"rows": rows, "note": "Unit growing-mode zeta at the bounce. Modulated columns use the assumed V7 spectrum source."}


# ---------------------------------------------------------------------------
# 3. Relic gravitons and quanta of phi
# ---------------------------------------------------------------------------
PHI_DEPTH = 250.0  # k/a over the rate of phi at the start in contraction and at the end


def phi_number(k_b: float, model: v7.Background, trace: list, end: np.ndarray, equations: str = "pair",
               depth: float = PHI_DEPTH) -> float:
    """Occupation of phi waves born in the contracting vacuum; k_b=k/a at the bounce in units of E_b^2/M_Pl.

    "pair": gauge-invariant (u, z) on constant-Psi slices, first-order system of cuscuton_common.
    "comoving": (zeta, a^3 Q_s zetadot) with Q_s and c_s^2 of V1, between the same end states.
    "test_field": delta phi with V'' in the unperturbed metric, an approximation.
    Fluids and the reheating source enter through the background only. The fluid share of the density at the
    end stays below 1e-3 even for the longest wave used here.
    """
    k = k_b * math.exp(end[5])
    def rate(y, b):
        return max(abs(b["v"]), math.sqrt(abs(v7.potential_derivatives(y[0], model.potential)[0])))

    # Start exactly at the given depth: the short-wave tail feels the starting moment.
    branch, y = v7.wave_start(model, trace, k, depth, rate)

    def frame(s, b):
        """Canonical normalization of the evolved variables; a free wave is a rotation."""
        K, a3 = (k * math.exp(-s[5]))**2, math.exp(3 * s[5])
        if equations == "test_field":
            return np.diag([(K * a3 * a3)**0.25, (K * a3 * a3)**-0.25])
        canonical = np.diag(cuscuton_frame_norm(K, b["v"], a3))
        if equations == "pair":
            return canonical
        return canonical @ np.linalg.inv(np.array(cuscuton_frame_to_comoving(b["H"], b["Hdot"], K, b["v"], a3)))

    def extra(s, b, _W, _wd):
        K, a3, v = (k * math.exp(-s[5]))**2, math.exp(3 * s[5]), b["v"]
        if equations == "pair":
            A = cuscuton_frame_rates(b["H"], K, v, b["Vp"])
        elif equations == "comoving":
            Q, cs2 = v1.compute_cs2_Qs(b["rho"], v * v / 2, b["H"] * b["Vp"] * v, K)
            A = (0.0, 1 / (a3 * Q), -a3 * Q * cs2 * K, 0.0)
        else:
            A = (0.0, 1 / a3, -a3 * (K + v7.potential_derivatives(s[0], model.potential)[0]), 0.0)
        return [A[0] * s[6] + A[1] * s[8], A[0] * s[7] + A[1] * s[9], A[2] * s[6] + A[3] * s[8], A[2] * s[7] + A[3] * s[9]]

    start = np.linalg.inv(frame(y, model.background(y, branch, -1.0)))
    y = v7.through_bounce(model, np.array([*y, *start.ravel()]), branch, extra, tuple(1e-11 * np.abs(start).max(axis=1).repeat(2)),
                       lambda s, b: k * math.exp(-s[5]) / b["v"] / depth - 1, 0.05)
    transfer = frame(y, model.background(y, "density")) @ y[6:].reshape(2, 2)
    require(abs(np.linalg.det(transfer) - 1) < 1e-5, f"Canonical transfer of phi at k={k_b}: {np.linalg.det(transfer)}")
    return float((np.sum(transfer**2) - 2) / 4)


def phi_quanta(ref: dict, model: v7.Background, trace: list, end: np.ndarray, per_charge: float) -> dict:
    """Delta N_eff of phi waves at the benchmark: two systems of equations, start depth and test field."""
    exponents = np.arange(-24, 15) / 16

    def total(**options):
        numbers = [phi_number(10.0**e, model, trace, end, **options) for e in exponents]
        spectrum = per_charge * v7.quanta_energy(exponents, numbers, hbar=model.hbar)
        return numbers, spectrum, float(trapezoid(spectrum, exponents * math.log(10)))

    numbers, spectrum, value = total()
    comoving = total(equations="comoving")[2] / value
    deep = total(depth=2 * PHI_DEPTH)[2] / value
    test_field = total(equations="test_field")[2]
    require(abs(comoving - 1) < 1e-3 and abs(deep - 1) < 1e-2, f"phi quanta: {comoving}, {deep}")
    require(max(spectrum[0], spectrum[-1]) < 0.05 * max(spectrum), "The phi spectrum is not contained in the grid")
    # Energy lost by a wave to the source: exp(-int 3 F/v dt), F=c v^3 S.
    path = [(y[0], 3 * (b["Fr"] + b["Fm"]) / b["v"]**2) for br, sg, y in trace if sg > 0 and br != "hubble" and y[5] < 30
            for b in (model.background(y, br),)]
    return {
        "k_over_a_bounce": [10.0**e for e in exponents], "phi_number": numbers, "delta_N_eff_per_lnk": spectrum.tolist(),
        "delta_N_eff_benchmark": value, "delta_N_eff_comoving_over_pair": comoving, "delta_N_eff_double_depth_over_pair": deep,
        "delta_N_eff_test_field": test_field, "log_energy_loss_to_reheating_source": float(trapezoid(*np.array(path).T[::-1])),
        "note": ("Vacuum in contraction, linear waves of phi with the cuscuton constraint. After the bounce phi is almost "
                 "massless, so the waves survive as radiation and are not thermalized. Test field: metric and cuscuton "
                 "perturbations dropped."),
    }


def section3_gravitons() -> dict:
    ref = v6.reference_cycle()
    model = v7.Background(ref)
    trace, end = model.full()
    exponents = np.arange(-32, 12) / 16  # beyond this |beta|^2 sinks into solver noise
    numbers = [v7.wave_number(10.0**e, model, trace, end) for e in exponents]
    direct = np.array([v7.wave_number_direct(10.0**e, model, trace, end) for e in exponents])
    difference = direct / np.array(numbers) - 1
    charge = v7.radiation_charge(ref, 0.0)
    spectrum = (2 * v7.quanta_energy(exponents, numbers, hbar=model.hbar) / charge).tolist()
    total = v7.DNEFF_PER_RATIO * float(trapezoid(spectrum, exponents * math.log(10)))
    total_direct = v7.DNEFF_PER_RATIO * float(trapezoid(np.array(spectrum) * direct / numbers, exponents * math.log(10)))
    bulk = np.array(numbers) > 1e-2
    checks = {"max_relative_difference_number_above_1e-2": float(np.abs(difference[bulk]).max()),
              "max_relative_difference_all": float(np.abs(difference).max()),
              "smallest_number": float(min(numbers)),
              "delta_N_eff_direct_over_bogoliubov": total_direct / total,
              "number_direct": direct.tolist()}
    require(checks["max_relative_difference_number_above_1e-2"] < 5e-3 and checks["max_relative_difference_all"] < 0.1,
            f"Graviton methods differ: {checks}")
    require(abs(total_direct / total - 1) < 2e-3, f"Graviton integrals differ: {total_direct}, {total}")
    half = [*range(0, len(spectrum), 2), len(spectrum) - 1]
    coarse = v7.DNEFF_PER_RATIO * float(trapezoid(np.array(spectrum)[half], exponents[half] * math.log(10)))
    require(abs(coarse / total - 1) < 1e-2, f"Refine the graviton grid: {coarse}, {total}")
    require(max(spectrum[0], spectrum[-1]) < 0.05 * max(spectrum), "The graviton spectrum is not contained in the grid")
    phi = phi_quanta(ref, model, trace, end, v7.DNEFF_PER_RATIO / charge)

    v4_result = json.loads(resolve_input_json(V4_JSON).read_text(encoding="utf-8"))
    scan = v4_result["section2_two_sided_treh_eb_window"]["refitted_coupling_scan"]["rows"]
    rows = []
    for r in scan:
        dilution = charge / v7.radiation_charge(ref, math.log(r["c_gam_r"] / v6.C_GAM_R))
        tensor, scalar = total * dilution, phi["delta_N_eff_benchmark"] * dilution
        H_b = v4.E_B_BENCH_GEV**2 / (math.sqrt(12) * v6.M_PL_GEV)
        H_reh = math.sqrt(math.pi**2 * 106.75 / 90) * r["T_reh_GeV"]**2 / v6.M_PL_GEV
        postulated = v4.gw_energy_estimate(H_b, H_reh)[1] / 5.6e-6
        rows.append({"c_gam_r": r["c_gam_r"], "T_reh_GeV": r["T_reh_GeV"], "passes_V4": r["passes"],
                     "delta_N_eff_gravitons": tensor, "delta_N_eff_phi": scalar, "delta_N_eff": tensor,
                     "delta_N_eff_V4_postulate": postulated,
                     "passes_with_cap_0p3": bool(r["passes"] and tensor < DNEFF_CAP_V4),
                     "ACT_DR6_pull_sigma": (N_EFF_STANDARD + tensor - N_EFF_ACT[0]) / N_EFF_ACT[1],
                     "delta_N_eff_phi_and_gravitons": tensor + scalar})

    def threshold(cap, key):
        """T_reh where the radiation in key equals cap, log-interpolated between V4 rows."""
        x = np.log([r[key] for r in rows])[::-1]
        require(x[0] < math.log(cap) < x[-1], f"Threshold {cap} lies outside the scan")
        return float(math.exp(np.interp(math.log(cap), x, np.log([r["T_reh_GeV"] for r in rows])[::-1])))

    bench = next(r for r in rows if r["c_gam_r"] == v6.C_GAM_R)

    def bounds(key):
        return {
            "delta_N_eff_benchmark": bench[key],
            "sampled_c_gam_r_passing_cap_0p3": [r["c_gam_r"] for r in rows if r["passes_V4"] and r[key] < DNEFF_CAP_V4],
            "sampled_c_gam_r_passing_ACT_2sigma": [r["c_gam_r"] for r in rows if r["passes_V4"] and r[key] < PROJECT_CUT],
            "T_reh_min_GeV_cap_0p3": threshold(DNEFF_CAP_V4, key),
            "T_reh_min_GeV_ACT_2sigma": threshold(PROJECT_CUT, key),
        }

    return {
        "k_over_a_bounce": [10.0**e for e in exponents], "graviton_number": numbers, "rho_GW_over_rho_r_per_lnk": spectrum,
        # Preserve every pre-E5 field's tensor-only meaning, including row flags.
        **bounds("delta_N_eff_gravitons"), "delta_N_eff_half_resolution": coarse,
        "delta_N_eff_gravitons_benchmark": total, "thermal_charge_benchmark": charge,
        "independent_method": checks, "phi_quanta": phi,
        "phi_and_gravitons": bounds("delta_N_eff_phi_and_gravitons"),
        "ratio_to_V4_postulate": bench["delta_N_eff_gravitons"] / bench["delta_N_eff_V4_postulate"],
        "rows": rows, "project_mean_plus_2sigma_cut": PROJECT_CUT,
        "standard_N_eff_ACT_pull_sigma": (N_EFF_STANDARD - N_EFF_ACT[0]) / N_EFF_ACT[1],
        "note": ("Unqualified fields and flags refer to gravitons only. ACT_2sigma is a project cut, not a likelihood. "
                 "Vacuum in contraction, linear tensor modes with unit speed, instantaneous g=106.75. The V2 operators "
                 "and the backreaction of gravitons and phi quanta on V4 are not included: z_eq and T_reh count the thermal "
                 "radiation only. The graviton integral ends where the spectrum has fallen below 5% of its peak. "
                 "The light field of V7 would add its own quanta, see chi_quanta there."),
    }


# ---------------------------------------------------------------------------
# 4. Recorded likelihood fits
# ---------------------------------------------------------------------------
def load_fits() -> dict:
    return json.loads(FITS_JSON.read_text(encoding="utf-8"))


def strong_cases(fits: dict) -> dict[str, dict]:
    """Best fits with delta0=1, one per data combination."""
    return {f["data"]: {n: f[n] for n in ("omega_m", "h", "c_de", "x_s_over_x0")}
            for f in fits["fits"] if f["model"] == "strong_screening" and f["delta0"] == 1.0}


def section4_fits(fits: dict) -> dict:
    rows = []
    for data in fits["data_combinations"]:
        group = [f for f in fits["fits"] if f["data"] == data]
        base = next(f for f in group if f["model"] == "lcdm")
        for f in group:
            if f is base:
                continue
            parts = {n: f["chi2_parts"][n] - base["chi2_parts"][n] for n in base["chi2_parts"]}
            require(abs(sum(parts.values()) - (f["chi2"] - base["chi2"])) < 0.05, f"Parts do not add up: {f}")
            gain, extra = base["chi2"] - f["chi2"], f["extra_parameters"]
            row = {"data": data, "model": f["model"], "delta0": f.get("delta0"), "delta_chi2": -gain,
                   "delta_AIC": 2 * extra - gain, "extra_parameters": extra,
                   "delta_chi2_parts": parts, "H0": 100 * f["h"], "omega_m": f["omega_m"]}
            if extra:
                p = float(chi2.sf(max(gain, 0.0), extra))
                row["nominal_sigma"] = float(norm.isf(p / 2))
            rows.append(row)
    return {
        "source": "data/v8_likelihood_fits.json", "validation": fits["validation"], "rows": rows,
        "note": ("Nominal significance uses Wilks' theorem for the listed extra parameters. LCDM is the boundary point "
                 "c_de = x_s = 0, where the theorem need not hold; V9 calibrates the strong-screening rows with toys, "
                 "including the choice between two delta0 values. Neither accounts for this region of the model "
                 "having been chosen after seeing the data. "
                 "Supernova samples overlap: do not combine rows."),
    }


# ---------------------------------------------------------------------------
# 5. Lower-energy candidate (not the benchmark or a new likelihood fit)
# ---------------------------------------------------------------------------
def benchmark_radiation(gravitons: dict, chi: dict) -> dict:
    """Disjoint contributions; V8 graviton numbers already count two polarizations."""
    return {"gravitons": gravitons["delta_N_eff_gravitons_benchmark"],
            "phi": gravitons["phi_quanta"]["delta_N_eff_benchmark"], "chi": chi["delta_N_eff_benchmark"]}


def solve_radiation_point(gravitons: dict, chi: dict, energy: float, coupling: float, *,
                          x_s_over_xtoday: float = 1e-3) -> tuple[dict, dict, dict]:
    """Project the three dimensionless production integrals, then refit and evolve.

    Keep the well shape and charge / hbar fixed. This is not a second calculation
    of the short-wave spectra on the refitted background. Return the summary,
    V6/V7 initial conditions and settled V4 cycle for additional diagnostics.
    """
    if not (0 < energy < math.inf and 0 < coupling < math.inf):
        raise ValueError("A finite positive bounce energy and coupling are required")
    components = benchmark_radiation(gravitons, chi)
    charge_scale = gravitons["thermal_charge_benchmark"] * (energy / v4.E_B_BENCH_GEV)**4 / DNEFF_PER_RATIO
    injected = sum(components.values()) * charge_scale
    amplitude, branching, _ = v4.calibrate_hbb(c_gam_r=coupling, E_b_ref_GeV=energy, quanta_per_bounce=injected,
                                              x_s_over_xtoday=x_s_over_xtoday)
    params = {"V_DE": amplitude, "f_mat": branching, "c_gam_r": coupling}
    run = v4.simulate_hbb_cycles(**params, E_b_ref_GeV=energy, quanta_per_bounce=injected, n_cycles=3,
                                 x_s_over_xtoday=x_s_over_xtoday)
    require(run["closed"], f"Candidate cycle did not close: {run}")
    previous, row = run["cycles"][-2:]
    v4.check_return_map(row, previous)
    require(abs(row["phi_bounce_mod_P"] - previous["phi_bounce_mod_P"]) < v4.RETURN_PHASE_TOL, "Bounce phase drift")
    require(abs((1 + row["z_eq_est"]) / (1 + v4.Z_EQ_TARGET) - 1) < 1e-6, "Equality drift")
    require(abs(row["rho_phi_today"] * energy**4 / v4.RHO_DE_OBS_GEV4 - 1) < 1e-6, "Dark energy drift")
    H0 = math.sqrt(row["x_today"] * (1 - row["x_today"]) / 3)
    ref = {"params": params, "E_b_GeV": energy, "rho_r0": injected, "phi": previous["phi_bounce_mod_P"],
           "x_s": row["x_s"], "N_today": row["N_today"], "k0": H0 * math.exp(row["N_today"])}
    thermal = radiation_charge(ref, 0.0)
    ratio = injected / thermal
    delta = {k: dn * charge_scale * DNEFF_PER_RATIO / thermal for k, dn in components.items()}

    # V6: adiabatic column at k0, one perfect radiation fluid. Check equality
    # on V4's time slice, not just the total expansion between two bounces.
    linear = v6.FullCycle(ref["k0"], ref["x_s"], params=params)
    samples = {"equality": row["N_equality"], "today": row["N_today"]}
    final, steps = linear.cycle(linear.start(ref["phi"], injected), samples=samples)
    ham, mom = (max(r[key] for r in steps) for key in ("ham", "mom"))
    require(max(ham, mom) < 1e-6, "Candidate constraint violation")
    eq = samples["equality"]["rr"] / samples["equality"]["rm"]
    require(abs(eq - 1) < 1e-6, "V6 and V4 disagree on equality")

    model = v7.Background(ref)
    trace, end = model.full()
    scales = v7.physical_scales(ref)
    before = next(y for br, sign, y in reversed(trace) if br == "density" and sign > 0 and y[5] < row["N_equality"])
    equal, _ = model.run(before, "density", lambda y, _b: y[5] - row["N_equality"], 1)
    eq7 = math.exp(equal[2] - equal[3])
    require(abs(eq7 - 1) < 1e-6, "V7 and V4 disagree on equality")
    require(abs(samples["today"]["rho"] / scales["rho_today"] - 1) < 1e-6, "Today's density differs")
    growth = {"V4": row["dN_total"], "V6": float(final[5]), "V7": float(end[5])}
    require(max(growth.values()) - min(growth.values()) < 1e-5, f"Cycles disagree: {growth}")
    response = v7.efold_response(ref, v7.MATTER_POWER, 1e-70, step=0.01)[0]
    expected = 0.25 / (1 + ratio)
    require(abs(response - expected) < 1e-6, "Fixed nonthermal charge response")
    pivot, _, tilt = v7.fit_tilt(ref, trace, end, model, scales)
    power = v7.chi_power(pivot, tilt, trace, end, model)[1]
    g = math.sqrt(v7.A_S / power) / expected
    summary = {
        "E_b_GeV": energy, **params, "benchmark_delta_N_eff": components,
        "benchmark_delta_N_eff_total": sum(components.values()),
        "charge_injected_each_bounce": injected, "thermal_charge": thermal, "quanta_over_thermal": ratio,
        "delta_N_eff": delta, "delta_N_eff_total": sum(delta.values()), "below_project_cut": sum(delta.values()) < PROJECT_CUT,
        "T_peak_thermal_GeV": row["T_peak_thermal_GeV"], "T_reh_thermal_GeV": row["T_reh_thermal_GeV"],
        "T_peak_over_ceiling": row["T_peak_thermal_GeV"] / (0.2 * v4.M_STAR_MAX_GEV),
        "z_eq": row["z_eq_est"], "rho_r_over_rho_m_at_V4_equality": {"V6": eq, "V7": eq7}, "dN_total": growth,
        "hamiltonian_error": ham, "momentum_error": mom, "kinetic_exponent_shift_delta": tilt, "modulation_g": g,
        "dN_dlnc_total_radiation": response, "expected_at_fixed_quanta": expected,
        "within_original_0p25_tolerance": abs(response - 0.25) < 1e-3,
        "note": ("Fixed V7/V8 production integrals rescaled by E_b^4. V4 refit and return on cycles 2 and 3; "
                 "V6 at k0 and V7 share the injected density. One perfect radiation fluid, no free streaming, "
                 "independent quanta perturbations, low multipoles, strong-screening fit or new V9 chains."),
    }
    return summary, ref, row


def section5_radiation_candidate(gravitons: dict, chi: dict) -> dict:
    """Keep the original candidate fixed even when exploring the vmf grid."""
    return solve_radiation_point(gravitons, chi, 1.6e16, 1e-7)[0]


def main() -> None:
    fits = load_fits()
    strong = strong_cases(fits)
    s1 = section1_dark_energy({"benchmark": BENCHMARK, **strong})
    print(json.dumps(s1, indent=1))
    s2 = section2_perturbations({n: strong[n] for n in ("planck_desi", "planck_desi_dovekie")})
    print(json.dumps(s2, indent=1))
    s3 = section3_gravitons()
    print(json.dumps(s3, indent=1))
    s4 = section4_fits(fits)
    print(json.dumps(s4, indent=1))
    v7_result = json.loads(resolve_input_json(v7.OUT_JSON).read_text(encoding="utf-8"))
    s5 = section5_radiation_candidate(s3, v7_result["section2_spectrum"]["chi_quanta"])
    print(json.dumps(s5, indent=1))
    payload = {
        "model_status": "standalone_lqc_cuscuton_v8_fitted_screening_scale_not_NVG",
        "section1_dark_energy": s1,
        "section2_perturbations": s2,
        "section3_gravitons": s3,
        "section4_likelihood_fits": s4,
        "section5_radiation_candidate": s5,
        "open_theoretical_questions": [
            "Why x_s is close to today's density.",
            "A Boltzmann code with the cuscuton perturbation equations instead of PPF.",
            "A spectrum source compatible with the strongly screened quadrupole.",
        ],
    }
    out_json = resolve_out_json(OUT_JSON)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved JSON -> {out_json}")


if __name__ == "__main__":
    main()
