#!/usr/bin/env python3
"""One short-wave production update on the two fitted E1_1 trajectories.

The input Q sets the background. The integrated charge is compared with it,
not fed back into the solution. As in V7/V8, no discrete injection is made
inside the mode evolution at the next bounce.
"""

from __future__ import annotations

import json
from multiprocessing import get_context

if __package__:
    from . import pivot_closure as pivot
else:
    import pivot_closure as pivot

import vmf_comparison as bridge
from cuscuton_common import require

closure, joint = pivot.closure, pivot.joint
OUTPUT = pivot.OUTPUT.with_name("production_closure.json")


def update(calibration):
    import camb

    name = calibration["model"]
    fits = json.loads(joint.OUTPUT.read_text())
    cycles = json.loads(closure.OUTPUT.read_text())
    source = json.loads(bridge.OUTPUT.read_text())
    require(camb.__version__ == fits["camb"] and cycles["point"] == source["production_check"]["point"]
            == pivot.POINT, "Incompatible production inputs")
    point = source["points"][pivot.POINT]
    par, = (p["mixed"]["parameters"] for p in fits["pairs"]
            if p["point"] == pivot.POINT and p["model"] == name and p["mnu_eV"] == pivot.MASS)
    row, = (r for r in cycles["rows"] if r["model"] == name and r["mnu_eV"] == pivot.MASS
            and r["release_start_ln_a"] == calibration["release_start_ln_a"])
    cycle, trace, end = pivot.fitted_cycle(point, row, cycles["phase_start"], par)
    window = pivot.WaveWindow(cycle, end[5])
    grav, chi, _ = bridge.inputs()
    shift = calibration["kinetic_exponent_shift_delta"]
    updated = bridge.integrate_wave_trace(grav, chi, dict(point, kinetic_exponent_shift_delta=shift),
                                          window, trace, end)
    original = source["production_check"]["components"]
    for species, result in updated["components"].items():
        require(result["modes"] == original[species]["modes"], "Production grid changed")
        result["over_previous_integral"] = result["charge"] / original[species]["charge"]
        result["delta_N_eff"] = result["charge"] * pivot.v8.DNEFF_PER_RATIO / point["thermal_charge"]
        result["over_frozen"] = result["delta_N_eff"] / point["delta_N_eff"][species]
    return {"model": name, "release_start_ln_a": row["release_start_ln_a"],
            "kinetic_exponent_shift_delta": shift, "max_N_after_bounce_sampled": window.max_N,
            "entropy_release_N": row["N_today"] + window.bath.start, **updated}


def compute():
    data = json.loads(pivot.OUTPUT.read_text())
    require(data["point"] == pivot.POINT and data["mnu_eV"] == pivot.MASS, "Wrong pivot calibration")
    point = json.loads(bridge.OUTPUT.read_text())["points"][pivot.POINT]
    with get_context("spawn").Pool(2) as pool:
        rows = pool.map(update, data["rows"])
    return {"point": pivot.POINT, "mnu_eV": pivot.MASS, "camb": data["camb"],
            "frozen_Q": point["charge_injected_each_bounce"], "frozen_delta_N_eff": point["delta_N_eff_total"],
            "thermal_charge": point["thermal_charge"], "rows": rows,
            "note": "One update on the fitted backgrounds; thermal normalization held fixed. "
                    "No feedback, new cycle shooting or likelihood fit."}


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(compute(), indent=2, allow_nan=False) + "\n")
