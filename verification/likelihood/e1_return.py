#!/usr/bin/env python3
"""Check the fitted weak branch *after* the third radiation update, without refitting.

Reconstruct the third incoming trajectory and its long modes, then follow
the outgoing state to the photon clock. Re-evaluate the original profile
with updated radiation and field response on two CLASS grids.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

if __package__:
    from . import e1_feedback as fitted
else:
    import e1_feedback as fitted

from cuscuton_common import require

pivot, feedback = fitted.pivot, fitted.feedback
engine = fitted.fit.engine
cr, v9 = engine.cr, engine.v9
OUTPUT = fitted.OUTPUT.with_name("e1_return.json")


def restore(base, point, row):
    """Resume just after the transfer, retaining both old fluid remnants."""
    q = row["Q_next"]
    y = np.array([row["next_phase"], math.sqrt(2 * row["kinetic_after"]),
                  q + row["rho_bath_end"], row["rho_dust_end"], 0., 0.])
    model, plasma, _ = feedback.reheat(base, y, q, point["thermal_charge"])
    require(abs(plasma / row["next_thermal_charge"] - 1) < 1e-8, "Cannot restore the hot plasma")
    return model


def return_pivot(previous, current, last, record):
    """Propagate the fixed exponent, not a new fit to the target tilt."""
    trace, end = previous.full()
    require(abs(end[5] - last["dN_total"]) < 1e-6 and
            abs(end[0] % pivot.v7.PERIOD - last["next_phase"]) < 1e-7, "Different incoming trajectory")
    window = feedback.WaveWindow(previous, end[5])
    ref = current.ref
    k = pivot.v7.K_PIVOT * ref["k0"] / pivot.v7.physical_scales(ref)["k0_inv_Mpc"]
    par = record["parameters"]
    results = []
    for depth in (pivot.DEPTH, pivot.DEEP):
        power = []
        for offset in (-1, 0, 1):
            born, late = pivot.v7.chi_power(k * math.exp(offset), record["delta"], trace, end, window, depth)
            require(late > 0 and abs(late / born - 1) < 1e-6, "Long chi mode changed across the bounce")
            power.append(float(late))
        g = 4 * math.sqrt(par["A_gamma_1e9"] * 1e-9 / power[1])
        results.append({"depth": depth, "power": power, "g_required": g,
                        "fixed_g_power_ratio": (record["g_direct"] / g)**2,
                        "n_s": 1 + 0.5 * math.log(power[2] / power[0])})
    return results


def evolved(case, record):
    par, row, cycles = record["parameters"], record["initial_background"], record["cycles"]
    point = case["point"]
    base, _, _ = pivot.fitted_cycle(point, row, cycles[0]["phase"], par)
    previous, current = (restore(base, point, c) for c in cycles[-2:])
    last = cycles[-1]
    start, _ = current.leave_bounce()
    frozen, _ = current.run(start, "density", lambda y, _: y[5] - 35, 1)
    today, _ = current.run(frozen, "density", lambda y, _: y[5] - current.ref["N_today"], 1)
    b = current.background(today, "density")
    unit = pivot.v8.today_x(1.) * (pivot.v4.E_B_BENCH_GEV / point["E_b_GeV"])**4
    h = math.sqrt(3 / unit) * b["H"]
    current.ref["k0"] = b["H"] * math.exp(current.ref["N_today"])
    updated = dict(point, phi_freeze=float(frozen[0]), charge_injected_each_bounce=last["Q_next"],
                   delta_N_eff_total=last["next_delta_N_eff"], thermal_charge=last["next_thermal_charge"])
    response = cr.freeze_response(updated, row, last["next_phase"])
    info = {"cycle": last["cycle"], "Q": last["Q_next"], "delta_N_eff": last["next_delta_N_eff"],
            "phi_freeze": updated["phi_freeze"], "field_response": response,
            "relative_H0_error": float(100 * h / par["H0"] - 1),
            "relative_omega_cb_error": float(b["rm"] / unit / (par["omega_b_h2"] + par["omega_c_h2"]) - 1),
            "pivot": return_pivot(previous, current, last, record)}
    return updated, info


def controls(samples):
    """Replay LCDM, then check both models' profiles on the finer CLASS grid."""
    archive = json.loads(OUTPUT.with_name("v9_class_posteriors.json").read_text())
    with np.load(samples, allow_pickle=False) as sample:
        profiles = sample["profile_points"][1::2]
    scores = {}
    for row in archive["posteriors"]:
        if row["model"] == "lcdm":
            name = row["data"]
            p = np.array([row["best"][key] for key in v9.NAMES[:7]])
            blocks, _ = v9.exact(p, "lcdm")
            score = float(sum(blocks[b] @ blocks[b] for b in v9.used_blocks(name)))
            require(abs(score - row["chi2_min"]) < 0.01, "Different LCDM reference")
            blocks, _ = v9.exact(p, "lcdm", extra=engine.REFINED)
            lcdm = float(sum(blocks[b] @ blocks[b] for b in v9.used_blocks(name)))
            q = profiles[engine.fit.COMBINATIONS.index(name)]
            vector, _, sizes = engine.exact(q, refined=True)
            weak = float(v9.block_chi2(vector[None, :], sizes, name)[0])
            scores[name] = {"lcdm_replay": score, "lcdm_refined": lcdm, "weak_refined": weak,
                            "refined_difference": weak - lcdm}
            print(name, "refined difference", weak - lcdm, flush=True)
    require(set(scores) == set(engine.fit.COMBINATIONS), "Missing LCDM control")
    return scores


def compute(data):
    case = engine.inputs()
    engine.cache_tag(data, case)  # also validates every data file
    engine.prepare(data, case)
    record = json.loads(fitted.OUTPUT.read_text())
    par = record["parameters"]
    updated, info = evolved(case, record)
    results = {}
    for stage in ("modulated", "refined"):
        before = cr.evaluate(("benchmark", stage, par, case["point"], case["u"]))
        after = cr.evaluate(("benchmark", stage, par, updated, info["field_response"]["u_per_ad"]))
        results[stage] = {"before": before, "after": after, "delta_chi2": after["chi2"] - before["chi2"]}
    require(abs(results["modulated"]["before"]["chi2"] - record["chi2_profile"]) < 0.01,
            "Did not reproduce the original profile")
    checks = controls(engine.OUTPUT.with_suffix(".npz"))
    require(abs(checks["planck_desi"]["weak_refined"] - results["refined"]["before"]["chi2"]) < 1e-5,
            "Different precision settings or profile points")
    return {"after_transfer": info, "planck_desi": results, "controls": checks,
            "note": "Update the radiation content, coherent modes, frozen field and response only. "
                    "Hold the seven fitted coordinates fixed. No new chains or profile search."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    args = parser.parse_args()
    OUTPUT.write_text(json.dumps(compute(args.data), indent=2, allow_nan=False) + "\n")
