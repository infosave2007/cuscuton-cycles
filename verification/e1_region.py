#!/usr/bin/env python3
"""Extra E1 nodes and an independent V5 turnaround gate. No likelihood fit.

The V5 random-phase ensemble is not the V6 adiabatic mode. Keep both
diagnostics, the original E1 screen, and the fitted-background test separate.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

import research_lqc_cuscuton_v5_turnaround as v5
import vmf_comparison as bridge
from cuscuton_common import require

v4, v6, v7, v8 = bridge.v4, bridge.v6, bridge.v7, bridge.v8
OUTPUT = Path(__file__).parent / "data" / "e1_region.json"
PROFILE = OUTPUT.with_name("e1_feedback.json")
# Coordinates here only: 10^15 GeV and 10^-7. Store physical values in the rows.
CORE_E = (13.45, 14.3, 14.95, 15.2, 15.45)
CORE_C = (2.15, 2.6, 3.2)
CORE = tuple(product(CORE_E, CORE_C))
EXTRA = (
    (4.8, 2.6), (26., 0.45),  # outside the original range of energies
    *((e, 2.6) for e in (13.2, 13.3, 13.35, 13.4, 15.9, 16.2, 16.35, 16.4, 16.45, 16.5)),
    *((13.45, c) for c in (0.3, 0.45, 0.5, 0.55, 0.6, 0.7, 1., 1.15, 1.22, 1.3, 5.4, 6.)),
    (15.45, 1.95), (15.45, 3.4), (15.9, 2.45), (15.9, 2.8), (16.5, 2.5), (16.5, 2.7),
)
DEEP = ((13.45, 1.22), (15.45, 3.2), (16.35, 2.6))
# Chosen after locating the opposing V5 and radiation-response edges.
STRESS = ((13.45, .5), (13.45, 1.22))
K_V5 = (0.1, 0.5, 0.7, 0.9, 1., 2., 10., 30., 100., 300., 1000.)
V5_LIMIT = 1.6
DELTA_LIMIT = .076  # Literal strict boundary; the V8 subtraction rounds a few ulps high.


def scaled_entry(phi, velocity, rr, rm, xs, potential, surface=10.):
    """Use the Hubble unit *at entry* for all fields, as in v5.v4_turnaround_entry."""
    rho = velocity**2 / 2 + potential(phi)[0] + rr + rm
    x = v5.invert_screened_rho_to_x(rho, 1., xs)
    require(abs(x / xs - surface) < 1e-6, "Wrong turnaround surface")
    h2 = x * (1 - x) / 3

    def scaled(ph):
        value, grad = potential(ph)
        return value / h2, grad / h2

    return dict(phi=float(phi), v=float(velocity / math.sqrt(h2)), w=xs / h2,
                rho_r=rr / h2, rho_m=rm / h2, potential=scaled)


def cycle_two(ref, scale=1e-3):
    """V4's second cycle, including injection at *both* bounces."""
    run = v4.simulate_hbb_cycles(**ref["params"], E_b_ref_GeV=ref["E_b_GeV"], n_cycles=2, x_s_over_xtoday=scale,
                                quanta_per_bounce=ref["rho_r0"], capture_turnaround=True)
    require(run["closed"], "No turnaround in cycle two")
    xs, (phi, vel, ur, um, _), _ = run["turnaround_entry"]
    potential = v4.make_periodic_hbb_potential(V_DE=ref["params"]["V_DE"])
    return scaled_entry(phi, vel, math.exp(ur), math.exp(um), xs, potential)


def model_entry(model, surface=10.):
    """Locate the same surface by density on a V7 or ThermalCycle trajectory."""
    xs = model.ref["x_s"]
    target = xs * (surface - 2 * math.expm1(-surface))
    y, _ = model.leave_bounce()
    y, _ = model.run(y, "density", lambda _, b: b["rho"] / target - 1, -1, max_step=0.05)
    b = model.background(y, "density")
    # Match energy and pressure once at entry. V5 evolves two perfect fluids,
    # not a massive-neutrino hierarchy or the time-dependent bath of the fit.
    dust = b.get("trace", 0.)
    require(0 <= dust <= b["rr"], "Inconsistent plasma trace")
    entry = scaled_entry(y[0], y[1], b["rr"] - dust, b["rm"] + dust, xs, model.potential, surface)
    return dict(entry, N=b["N"], H=b["H"])


def turnaround(entry):
    # Use the actual V5 transfer, not a proxy based on the V4 potential.
    # section2_v4_physical_curvature would abort on the first failure.
    modes = [v5.v4_transfer(entry, k) for k in K_V5]
    peak = [m["path_max"] for m in modes]
    small = [v5.v4_transfer(entry, k)["long_wave_shift"] for k in (0.01, 0.02, 0.04)]
    order = [math.log2(y / x) for x, y in zip(small, small[1:])]
    i = peak.index(max(peak))
    return {"phi_mod_P": entry["phi"] % v7.PERIOD, "v_over_H": entry["v"],
            "rho_r_over_H2": entry["rho_r"], "rho_m_over_H2": entry["rho_m"],
            "path_peaks": peak, "max_rms": peak[i], "k_at_max": K_V5[i], "H_at_max": modes[i]["H_at_path_max"],
            "max_at_events": max(max(m["ratios"]) for m in modes), "long_order": order,
            "within_V5_limits": max(peak) < V5_LIMIT and all(abs(o - 2) < 0.1 for o in order)}


def failures(row):
    """Local selection only. The two radiation components have different entropy."""
    resp = row["response"]
    checks = {
        "epochs": row["N_matter"] > 5 and row["N_dark_energy"] > 1,
        "H_b": row["H_b_over_ceiling"] < 1,
        "T_peak": row["T_peak_over_ceiling"] < 1,
        "GW": max(row["GW_over_cap"]) < 1,
        "g": row["modulation_g"] <= 1,
        "second_order": row["second_over_first"] < .1,
        "Delta_N_eff": row["delta_N_eff_total"] < DELTA_LIMIT,
        "response": all(abs(resp[epoch][key] - .25) < bridge.RESPONSE_TOL
                        for epoch in ("radiation", "matter") for key in ("first", "first_half_step")),
        "curvature": abs(resp["radiation"]["second"]) < 1e-3,
        "matter_thermal": abs(row["S_m_thermal"]) < 1e-6,
        "loops": row["max_loop_indicator"] < 1e-2,
    }
    return [name for name, passed in checks.items() if not passed]


def local(point, ref, settled, model, trace):
    response = bridge.response_checks(ref)
    split = bridge.split_checks(ref, point, response)
    energy = point["E_b_GeV"]
    hb = energy**2 / (math.sqrt(12) * v6.M_PL_GEV)
    hr = math.sqrt(math.pi**2 * v4.G_STAR_REH / 90) * point["T_reh_thermal_GeV"]**2 / v6.M_PL_GEV
    gw = [v4.gw_energy_estimate(hb, hr, slope)[1] / (5.6e-6 * .3) for slope in (1., 3.)]
    t = 1 - v7.N_S
    pivot = v7.K_PIVOT / v7.physical_scales(ref)["k0_inv_Mpc"]
    # Extrapolation of the calibrated power law up to k/a_b = 1, not a UV integral.
    variance = v7.A_S * pivot**t * (-math.expm1(t * math.log(ref["k0"]))) / t
    second = 2 * (1 + point["quanta_over_thermal"]) * math.sqrt(variance)
    loops = v7.section1_one_loop(trace, model)["maximum_over_cycle"]
    row = {k: point[k] for k in ("E_b_GeV", "c_gam_r", "V_DE", "f_mat", "T_peak_over_ceiling",
                                 "T_reh_thermal_GeV", "quanta_over_thermal", "delta_N_eff_total", "z_eq",
                                 "kinetic_exponent_shift_delta", "modulation_g", "thermal_charge",
                                 "charge_injected_each_bounce")}
    row.update(N_matter=settled["N_matter"], N_dark_energy=settled["N_dark_energy"],
               phase_drift=abs(settled["phi_bounce_mod_P"] - ref["phi"]),
               rho_de_over_target=settled["rho_phi_today"] * energy**4 / v4.RHO_DE_OBS_GEV4,
               constraints_k0=max(point["hamiltonian_error"], point["momentum_error"]),
               H_b_over_ceiling=hb / v4.M_STAR_MAX_GEV, GW_over_cap=gw,
               second_over_first=second, max_loop_indicator=max(loops.values()), response=response,
               S_m_thermal=split["S_m_thermal"], S_Q_thermal=split["S_Q_thermal"])
    row["local_failures"] = failures(row)
    return row


def extended(point, model, trace, end, grav, chi):
    """Secondary diagnostics at three named nodes, never propagated to the rest."""
    ref = model.ref
    d, k0 = point["kinetic_exponent_shift_delta"], ref["k0"]
    scales = v7.physical_scales(ref)
    pivot = k0 * v7.K_PIVOT / scales["k0_inv_Mpc"]
    inferred = v7.A_S / (point["modulation_g"] * point["expected_at_fixed_quanta"])**2
    deep = v7.chi_power(pivot, d, trace, end, model, depth=1000.)[1]
    long = [v7.chi_power(k * k0, d, trace, end, model) for k in (.01, 1., 1e4)]
    reset = [v7.reset_gain(k * k0, trace, model, 30 * scales["H0_unit"], d) for k in (.01, 1., 30., 1e3, 1e4)]
    adiabatic = []
    for k in (.001, .1, 1., 10., 100., 1000.):
        fc = v6.FullCycle(k * k0, ref["x_s"], params=ref["params"])
        _, steps = fc.cycle(fc.start(ref["phi"], ref["rho_r0"]))
        adiabatic.append(dict(k_over_k0=k, zeta_max=max(abs(s["zeta"][0]) for s in steps),
                              constraints=max(max(s["ham"], s["mom"]) for s in steps)))
    return {"V6_adiabatic": adiabatic, "chi_long_drift": max(abs(b / a - 1) for a, b in long),
            "pivot_depth_drift": abs(deep / inferred - 1), "reset_ln_gain": reset,
            "production": bridge.integrate_wave_trace(grav, chi, point, model, trace, end)}


def solve(coords, phi_factor=1.):
    grav, chi, _ = bridge.inputs()
    # A change to the projected phi *charge* only, never to its potential.
    grav["phi_quanta"]["delta_N_eff_benchmark"] *= phi_factor
    point, ref, settled = v8.solve_radiation_point(grav, chi, coords[0] * 1e15, coords[1] * 1e-7)
    model = v7.Background(ref)
    trace, end = model.full()
    row = local(point, ref, settled, model, trace)
    row["V5"] = turnaround(cycle_two(ref))
    if coords in DEEP and phi_factor == 1.:
        row["extended"] = extended(point, model, trace, end, grav, chi)
    print(coords, phi_factor, row["local_failures"], row["V5"]["max_rms"], file=sys.stderr, flush=True)
    return row


def by_hubble(entry, k):
    """Two scalar columns, using H (monotone) instead of the V5 time grid.

    Compare the standard isotropic canonical ensemble with initial u weights
    1/2 and 2. Only the middle value is a reproduction of V5.
    """
    def rhs(h, y):
        phi, v, n = y[:3]
        grad = entry["potential"](phi)[1]
        rr, rm = entry["rho_r"] * math.exp(-4 * n), entry["rho_m"] * math.exp(-3 * n)
        dh = -(v * v / 2 + 2 * rr / 3 + rm / 2) / (1 + 2 * math.exp(-3 * h * h / entry["w"]))
        rates, _ = v5.fluid_rates(h, k * k * math.exp(-2 * n), v, grad, rr, rm, y[3:].reshape(6, 2))
        return np.concatenate(([v, -3 * h * v - grad, h], np.ravel(rates))) / dh

    norm = v5.cuscuton_frame_norm(k**2, entry["v"], 1.)
    y0 = np.r_[entry["phi"], entry["v"], 0., (np.eye(6, 2) / norm).ravel()]
    sol = solve_ivp(rhs, (1., -12.), y0, method="DOP853", rtol=1e-11, atol=1e-14,
                    t_eval=np.linspace(1., -12., 8001))
    require(sol.success, "H-coordinate transfer failed")
    u, z = sol.y[3:].reshape(6, 2, -1)[:2]
    a, b = z - sol.t * u / sol.y[1]
    return [float(np.max(np.hypot(r * a, b)) / math.hypot(r * a[0], b[0])) for r in (.5, 1., 2.)]


def sensitivity(model, original):
    """Vary the initial surface, *reinitializing* the ensemble on each slice."""
    center = model_entry(model)
    rows = []
    for surface in (5., 8., 10., 12., 20.):
        entry = center if surface == 10. else model_entry(model, surface)
        peaks = [by_hubble(entry, k) for k in K_V5[:6]]
        if surface == 10.:
            gap = max(abs(p[1] - v) for p, v in zip(peaks, original["path_peaks"]))
            require(gap < 1e-4, "V5 and H-coordinate integrations disagree")
        # Follow k/H_in = 0.7 of the standard experiment, now at fixed comoving k.
        k = .7 * center["H"] / entry["H"] * math.exp(center["N"] - entry["N"])
        # Resolve the broad crest between the V5 samples; not a global optimum.
        peak = minimize_scalar(lambda q: -by_hubble(entry, q)[1], bounds=(.2, 1.5),
                               method="bounded", options={"xatol": 1e-4})
        require(peak.success, "Unresolved local crest")
        rows.append(dict(x_over_xs=surface, k_same_mode=k, same_mode_peak=by_hubble(entry, k)[1],
                         local_k=peak.x, local_peak=-peak.fun,
                         six_mode_max_by_u_weight=np.max(peaks, axis=0).tolist()))
    return {"max_abs_drift_first_six": gap, "slices": rows}


def archive_control(name):
    """Use a fresh cycle two at the three old points, not their BAO fits."""
    point = bridge.read_json(bridge.OUTPUT)["points"][name]
    ref = dict(params={k: point[k] for k in ("V_DE", "f_mat", "c_gam_r")},
               E_b_GeV=point["E_b_GeV"], rho_r0=point["charge_injected_each_bounce"])
    result = turnaround(cycle_two(ref))
    if name == "E1_1":
        # A second route, integrating from the actual settled bounce with V7.
        run = v4.simulate_hbb_cycles(**ref["params"], E_b_ref_GeV=ref["E_b_GeV"],
                                    n_cycles=2, quanta_per_bounce=ref["rho_r0"])
        state = run["cycles"][-1]
        model = v7.Background(dict(ref, x_s=state["x_s"], phi=state["phi_bounce_mod_P"]))
        result["sensitivity"] = sensitivity(model, result)
    return result


def fitted_control():
    """The measured-temperature profile, not the ideal-fluid refit."""
    import camb
    from likelihood import radiation_feedback as feedback

    record = bridge.read_json(PROFILE)
    par, row = record["parameters"], record["initial_background"]
    first, last = record["cycles"][0], record["cycles"][-1]
    require(record["point"] == "E1_1" and row["model"] == "benchmark" and row["mnu_eV"] == .06
            and camb.__version__ == "1.6.0", "Unexpected fitted background")
    point = bridge.read_json(bridge.OUTPUT)["points"][record["point"]]
    require(point["charge_injected_each_bounce"] == first["Q"] and point["c_gam_r"] == row["c_gam_r"],
            "Profile does not start at E1_1")
    base, _, _ = feedback.pivot.fitted_cycle(point, row, first["phase"], par)
    result = turnaround(model_entry(base))
    # Retain old fluids and the new quanta after the third transfer.
    y = np.array([last["next_phase"], math.sqrt(2 * last["kinetic_after"]),
                  last["Q_next"] + last["rho_bath_end"], last["rho_dust_end"], 0., 0.])
    evolved, thermal, _ = feedback.reheat(base, y, last["Q_next"], point["thermal_charge"])
    require(abs(thermal / last["next_thermal_charge"] - 1) < 1e-8, "Wrong bath after transfer")
    return dict(H0=par["H0"], x_s=base.ref["x_s"], x_s_over_x0=row["x_s_over_x0"],
                V_DE=row["V_DE"], f_mat=row["f_mat"], camb=camb.__version__,
                initial=result, sensitivity=sensitivity(base, result),
                after_third_transfer=turnaround(model_entry(evolved)))


def photon_control(coords):
    """Transfer the *parameters*, not the likelihood, of the weak profile."""
    from likelihood import pivot_closure as pivot

    record = bridge.read_json(PROFILE)
    par, phase = record["parameters"], record["cycles"][0]["phase"]
    pair = dict(model="benchmark", mnu_eV=pivot.MASS, mixed=dict(parameters=par))
    grav, chi, _ = bridge.inputs()
    point, ref, _ = v8.solve_radiation_point(grav, chi, coords[0] * 1e15, coords[1] * 1e-7)
    point["phi_freeze"] = bridge.phi_freeze(ref)
    row = pivot.closure.close(point, pair, phase, record["initial_background"]["release_start_ln_a"])
    power, _ = pivot.trajectory(point, row, phase, par)
    shift, g = pivot.calibrate(power, par["n_s"], par["A_gamma_1e9"] * 1e-9, pivot.DEPTH)
    return {"E_b_GeV": ref["E_b_GeV"], "c_gam_r": point["c_gam_r"], "delta": shift, "g": g,
            "phi_freeze": row["phi_freeze"], "V_DE": row["V_DE"], "f_mat": row["f_mat"],
            "max_H_drift": max(map(abs, row["H_over_CAMB_minus_one"])), "phase_error": row["phase_error"]}


def charge_control(coords, multiplier):
    """Refit the two backgrounds straddling the conflict, not the full region."""
    row = solve(coords, phi_factor=multiplier)
    return dict(E_b_GeV=row["E_b_GeV"], c_gam_r=row["c_gam_r"], phi_factor=multiplier,
                Q=row["charge_injected_each_bounce"], R=row["response"]["radiation"]["first"],
                V5_peak=row["V5"]["max_rms"], local_failures=row["local_failures"])


def summary(rows):
    lookup = {(r["E_b_GeV"], r["c_gam_r"]): r for r in rows}
    expected = {(e * 1e15, c * 1e-7) for e, c in CORE + EXTRA}
    old = bridge.read_json(bridge.GRID)
    require(old["sha256"] == bridge.E1_SHA256 and not expected.intersection((e, c) for e, c, *_ in old["rows"]),
            "Overlap with archive")
    require(len(rows) == len(lookup) == len(CORE + EXTRA) and set(lookup) == expected, "Incomplete or repeated nodes")
    for r in rows:
        require(failures(r) == r["local_failures"], "Incorrect local status")
    local_rows = [r for r in rows if not r["local_failures"]]
    core = [lookup[e * 1e15, c * 1e-7] for e, c in CORE]
    return {"nodes": len(rows), "below_delta_caps": {str(cap): sum(r["delta_N_eff_total"] < cap for r in rows)
                                                      for cap in (DELTA_LIMIT, .17, .3)},
            "local": len(local_rows), "V5": sum(r["V5"]["within_V5_limits"] for r in rows),
            "local_and_V5": sum(r["V5"]["within_V5_limits"] for r in local_rows),
            "core": {"E_b_1e15_GeV": CORE_E, "c_gam_r_1e7": CORE_C, "nodes": len(core),
                     "local": sum(not r["local_failures"] for r in core),
                     "s_grid": min(math.log(max(CORE_E) / min(CORE_E)) / math.log(1.5),
                                   math.log(max(CORE_C) / min(CORE_C)) / math.log(3.))}}


def assemble(rows, pool):
    controls = ("V8_candidate", "E1_1", "E1_2")
    fitted = pool.apply_async(fitted_control)
    archive = dict(zip(controls, pool.map(archive_control, controls)))
    archive["V5_original"] = turnaround(v5.v4_turnaround_entry())
    return {"summary": summary(rows), "k_over_H_in": K_V5, "archive": archive, "profile": fitted.get(),
            "profile_parameters_at_new_points": pool.map(photon_control, DEEP),
            "phi_charge_sensitivity": pool.starmap(charge_control, product(STRESS, (.97, 1.03))),
            "rows": sorted(rows, key=lambda r: (r["E_b_GeV"], r["c_gam_r"])),
            "scope": "Finite nodes, not an allowed region. E1 local cuts and the separate V5 linear rms gate. "
                     "Only the three extended rows have new short-wave integrals. The fitted profile and its "
                     "photon calibration are controls, not the V4 ideal fluid selection. No likelihood update."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--write", action="store_true", help="Replace the supplementary JSON; default: stdout")
    args = parser.parse_args()
    nodes = DEEP + tuple(c for c in CORE + EXTRA if c not in DEEP)
    with get_context("spawn").Pool(args.jobs) as pool:
        data = assemble(pool.map(solve, nodes, chunksize=1), pool)
    text = json.dumps(data, indent=2, allow_nan=False)
    if args.write:
        OUTPUT.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
