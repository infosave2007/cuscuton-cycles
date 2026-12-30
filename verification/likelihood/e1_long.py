#!/usr/bin/env python3
"""Fifty consecutive backgrounds at the frozen weak E1_1 Planck + DESI profile.

Integrate all short modes at preselected bounces. Between checks, hold the
last *production* charge, not the total radiation, fixed. Every step still
transfers kinetic energy, carries the remnant fluids and evolves the clock.
"""

from __future__ import annotations

import hashlib
import json
import math
from multiprocessing import get_context

if __package__:
    from . import radiation_feedback as feedback
else:
    import radiation_feedback as feedback

from cuscuton_common import require

pivot = feedback.pivot
SOURCE = feedback.OUTPUT.with_name("e1_feedback.json")
OUTPUT = SOURCE.with_name("e1_long.json")
CYCLES = 50
CHECKS = (1, 2, 10, 25, 40, 50)


def inputs():
    """Restore the profile and shot potential, without calling a fitter or shooter."""
    import camb

    record = json.loads(SOURCE.read_text())
    row = record["initial_background"]
    require(record["point"] == pivot.POINT and record["data"] == "planck_desi" and
            row["model"] == feedback.MODEL and row["mnu_eV"] == pivot.MASS and
            row["release_start_ln_a"] == feedback.RELEASE and camb.__version__ == "1.6.0",
            "Different weak-branch inputs")
    point = json.loads(feedback.bridge.OUTPUT.read_text())["points"][pivot.POINT]
    first = record["cycles"][0]
    require(first["Q"] == point["charge_injected_each_bounce"], "Inconsistent seed charge")
    base, _, _ = pivot.fitted_cycle(point, row, first["phase"], record["parameters"])
    return base, point, record


def today(model, parameters):
    """Stop the same expansion at the photon clock; exclude neutrinos from omega_cb."""
    y, _ = model.leave_bounce()
    y, _ = model.run(y, "density", lambda s, _b: s[5] - model.ref["N_today"], 1)
    b = model.background(y, "density")
    unit = pivot.v8.today_x(1.0) * (pivot.v4.E_B_BENCH_GEV / model.ref["E_b_GeV"])**4
    H0 = float(100 * math.sqrt(3 / unit) * b["H"])
    omega = float(b["rm"] / unit)
    return {"H0": H0, "omega_cb_h2": omega, "relative_H0_error": H0 / parameters["H0"] - 1,
            "relative_omega_cb_error": omega / (parameters["omega_b_h2"] + parameters["omega_c_h2"]) - 1}


def sequence(seed):
    factor, displacement = seed
    base, point, record = inputs()
    grav, chi, _ = feedback.bridge.inputs()
    q = factor * base.ref["rho_r0"]
    before = base.bounce_background(base.ref["phi"] + displacement)
    initial, _ = feedback.inject(before, q)
    model, thermal, dust = feedback.reheat(base, initial, q, point["thermal_charge"])
    rows, checks = [], []
    held = None
    for i in range(1, CYCLES + 1):
        clock = today(model, record["parameters"])
        trace, end = model.full()
        N = float(end[5])
        target = 1 + 2 * model.x_s
        residual = float(model.background(end, "bounce", -1)["rho"] - target)
        old_q, bath_error, dust_error = feedback.remnants(model, end, thermal, dust)
        if i in CHECKS:
            window = feedback.WaveWindow(model, N)
            settings = {"kinetic_exponent_shift_delta": record["delta"], "thermal_charge": thermal}
            result = feedback.bridge.integrate_wave_trace(grav, chi, settings, window, trace, end)
            components = result["components"]
            direct = sum(c["charge"] for c in components.values())
            miss = direct / held - 1 if held is not None else None
            require(miss is None or abs(miss) < 1e-6, "Refine the checkpoint schedule")
            checks.append({"cycle": i, "components": components, "direct_over_held_minus_one": miss,
                           "max_wave_N": window.max_N})
            held = direct
            print(f"seed {factor:g}, check {i}: Q={direct:.12g}, relative miss={miss}", flush=True)
        require(held is not None and held > 0, "No initial production calculation")
        next_q = old_q + held
        after, error = feedback.inject(end, held)
        following, next_thermal, next_dust = feedback.reheat(base, after, next_q, point["thermal_charge"])
        outgoing = float(following.background(after, "bounce")["rho"] - target)
        require(max(abs(residual), abs(outgoing)) < 1e-12, "Bounce density drift")
        rows.append({"cycle": i, "production_from_cycle": checks[-1]["cycle"], "Q": q, "Q_produced": held,
                     "Q_diluted": old_q, "Q_next": next_q, "thermal_charge": thermal,
                     "delta_N_eff": pivot.v8.DNEFF_PER_RATIO * q / thermal, "phase": model.ref["phi"],
                     "next_phase": following.ref["phi"], "dN_total": N, "N_today": model.ref["N_today"],
                     "transfer_error": error, "incoming_error": residual, "outgoing_error": outgoing,
                     "bath_dilution_error": bath_error, "dust_dilution_error": dust_error, **clock})
        model, thermal, dust, q = following, next_thermal, next_dust, next_q
    final = {"Q": q, "thermal_charge": thermal, "delta_N_eff": pivot.v8.DNEFF_PER_RATIO * q / thermal,
             "phase": model.ref["phi"], **today(model, record["parameters"])}
    return {"seed_factor": factor, "phase_displacement": displacement, "checks": checks, "cycles": rows,
            "total_log_growth": math.fsum(r["dN_total"] for r in rows), "after_last_transfer": final}


def compute():
    with get_context("spawn").Pool(2) as pool:
        runs = pool.map(sequence, ((1.0, 0.0), (2.0, 1e-3)))
    return {"source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            "point": pivot.POINT, "model": feedback.MODEL, "data": "planck_desi", "runs": runs,
            "note": "Fixed parameters. Fifty background cycles per seed. Recompute 176 modes only at checks; "
                    "otherwise use the last production integral. Discrete feedback, not a stability proof."}


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(compute(), indent=2, allow_nan=False) + "\n")
