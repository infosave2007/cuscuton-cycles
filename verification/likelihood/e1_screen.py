#!/usr/bin/env python3
"""Post-selection stress test of the screening scale at fixed E1_1 inputs.

First hold H0 fixed, then adjust only H0 to restore the acoustic angle.
These are conditional transfers, not minima or a posterior over the scale.
"""
from __future__ import annotations

import argparse
import json
import math
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar

if __package__:
    from . import e1_continuous as continuous
    from . import screening_path
else:
    import e1_continuous as continuous
    import screening_path

import e1_region as region
from cuscuton_common import require

modes = continuous.modes
cr = modes.fitted.fit.engine.cr
OUTPUT = modes.OUTPUT.with_name("e1_screen.json")
CANDIDATE = 0.08
SCALES = (0.00005, 0.0001, 0.00025, 0.0005, 0.001, 0.004, 0.02, 0.05, 0.07, 0.08, 0.095)


def entry_checks(model, surface):
    """V5's original 11 modes, plus a local search between the sampled low-k modes."""
    entry = region.model_entry(model, surface)
    result = region.turnaround(entry)
    # The fixed 11-mode grid need not include the actual maximum. No claim
    # about other wavelengths or initial ensembles.
    trial = minimize_scalar(lambda k: -region.v5.v4_transfer(entry, k)["path_max"],
                            bounds=(0.1, 3.), method="bounded", options={"xatol": 0.002})
    require(trial.success, "Could not refine the low-k maximum")
    return dict(result, x_over_x_s=surface, N_after_today=entry["N"]-model.ref["N_today"],
                peak_low_k=float(-trial.fun), peak_at=float(trial.x),
                passes=bool(result["within_V5_limits"] and -trial.fun < region.V5_LIMIT))


def evaluate(scale, h0=None):
    base, point, record = modes.setup(scale, h0)
    par, row = record["parameters"], record["initial_background"]
    standard = entry_checks(base, 10.)
    # Match x/x0 (not physical rho, whose map to x changes with screening).
    same = standard if scale == 0.001 else entry_checks(base, 0.01/scale)
    phase = json.loads(modes.fitted.OUTPUT.read_text())["cycles"][0]["phase"]
    response = cr.freeze_response(point, row, phase)
    scores = {"ordinary": cr.evaluate(("s="+str(scale), "modulated", par, point, response["u_per_ad"]))}
    if scale in (0.001, 0.0001, CANDIDATE) or h0 is not None:
        scores["refined"] = cr.evaluate(("s="+str(scale), "refined", par, point, response["u_per_ad"]))
    return {"x_s_over_x0": scale, "H0": par["H0"], "V_DE": row["V_DE"], "f_mat": row["f_mat"], "dN": row["dN_total"],
            "g": record["g_direct"], "delta": record["delta"], "phase_error": row["phase_error"],
            "standard": standard, "fixed_x_ratio": same, "planck_desi": scores,
            "both_V5_and_g": bool(standard["passes"] and same["passes"] and record["g_direct"] <= 1)}


def load(data):
    import hashlib

    name, (_, sha) = next(iter(cr.likelihood.SOURCES.items()))
    require(hashlib.sha256((data/name).read_bytes()).hexdigest() == sha, "Different Planck and DESI bundle")
    cr.likelihood.load_planck(data/name)


def scan(data, jobs):
    rows = []
    with get_context("spawn").Pool(jobs, initializer=load, initargs=(data,)) as pool:
        for row in pool.imap(evaluate, SCALES):
            print(row["x_s_over_x0"], row["standard"]["peak_low_k"], row["fixed_density"]["peak_low_k"],
                  row["planck_desi"]["ordinary"]["chi2"], flush=True)
            rows.append(row)
    return rows


def adjusted(scale):
    """Restore the *computed* acoustic angle, not the V9 smooth proxy for it."""
    original = json.loads(modes.fitted.OUTPUT.read_text())["parameters"]
    point = json.loads(modes.feedback.bridge.OUTPUT.read_text())["points"]["E1_1"]
    angle = screening_path.geometry(original, point)[0]
    trial = dict(original, c_de=1.3, ln_x_s_over_x0=math.log(scale))

    def residual(h):
        return screening_path.geometry(dict(trial, H0=h), point)[0] - angle

    h = brentq(residual, 63, 72, xtol=1e-6)
    require(abs(residual(h)) < 1e-7, "Failed to restore the acoustic angle")
    return dict(evaluate(scale, h), theta_star_100=angle)


def conditional(data, jobs):
    with get_context("spawn").Pool(jobs, initializer=load, initargs=(data,)) as pool:
        return pool.map(adjusted, (0.07, CANDIDATE, 0.095))


class ExitModel(modes.feedback.closure.ThermalCycle):
    """Resume *after* the wave handoff, not at a freshly initialized bounce."""
    def __init__(self, base, state, q):
        super().__init__(dict(base.ref, rho_r0=q), base.bath)
        self.out = np.array(state)
        self.out[2:4] = np.log(self.out[2:4])

    def leave_bounce(self):
        return self.out.copy(), None


def returned(base, record, point, last):
    q = last["Q"]+last["carried_Q"]
    model = ExitModel(base, last["outgoing"], q)
    today = record["parameters"]["H0"]
    hot, _ = model.run(model.out, "density", lambda s, _: s[5]-20, 1)
    thermal = math.exp(hot[2]+4*hot[5])-q
    model.ref["N_today"] += math.log(thermal/point["thermal_charge"])/4
    frozen, _ = model.run(hot, "density", lambda s, _: s[5]-35, 1)
    final, _ = model.run(frozen, "density", lambda s, _: s[5]-model.ref["N_today"], 1)
    b = model.background(final, "density")
    unit = modes.v8.today_x(1.)*(modes.pivot.v4.E_B_BENCH_GEV/point["E_b_GeV"])**4
    h0 = 100*math.sqrt(3/unit)*b["H"]
    updated = dict(point, delta_N_eff_total=modes.v8.DNEFF_PER_RATIO*q/thermal,
                   charge_injected_each_bounce=q, thermal_charge=thermal, phi_freeze=float(frozen[0]))
    response = cr.freeze_response(updated, record["initial_background"], last["phase"])
    # Compare at fixed cosmological parameters. Reuse the V9 frozen-field
    # derivative prescription; no perturbations of the new wave stress in CLASS.
    scores = {stage: cr.evaluate(("after_50", stage, record["parameters"], updated, response["u_per_ad"]))
              for stage in ("modulated", "refined")}
    surfaces = [0.01/CANDIDATE, 0.25, 0.5, 1., 2., 3., 5., 7., 10.]
    checks = [entry_checks(model, s) for s in surfaces]
    return {"V5": checks, "H0": float(h0), "relative_H0_error": float(h0/today-1),
            "phi_freeze": updated["phi_freeze"], "delta_N_eff": updated["delta_N_eff_total"],
            "response_approximation": response, "planck_desi": scores}


def candidate(h0, jobs, *, save_exit=False):
    waves = modes.compute(jobs, scale=CANDIDATE, h0=h0)
    base, point, record = modes.setup(CANDIDATE, h0)
    band = continuous.Band(waves, base.hbar)
    return continuous.sequence(base, point, record, band, 50, save_exit=save_exit)


def combine(data, scan_rows, shifted, fixed_run, matched_run, discrete_check):
    h0 = next(r["H0"] for r in shifted if r["x_s_over_x0"] == CANDIDATE)
    base, point, record = modes.setup(CANDIDATE, h0)
    load(data)
    after = returned(base, record, point, matched_run[-1])
    return {"scale": CANDIDATE, "fixed_H0": scan_rows, "matched_angle": shifted,
            "profile": record, "pair_check": discrete_check, "after_50": after,
            "fixed_H0_trajectory": fixed_run, "matched_trajectory": matched_run,
            "scope": "Screening-scale sensitivity at E1_1, fixed H0 then fixed theta_star. "
                     "Two conditional 50-cycle test-field runs at s=0.08. No new posterior. "
                     "Each V5 surface resets the random-phase ensemble."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    grid = scan(args.data, args.jobs)
    shifted = conditional(args.data, args.jobs)
    h0 = next(r["H0"] for r in shifted if r["x_s_over_x0"] == CANDIDATE)
    base, point, record = modes.setup(CANDIDATE, h0)
    pair = modes.feedback.sequence(1., setup=(base, point, record["delta"]), cycles=1)["cycles"][0]
    trial = candidate(None, args.jobs)
    matched = candidate(h0, args.jobs, save_exit=True)
    result = combine(args.data, grid, shifted, trial, matched, pair)
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
