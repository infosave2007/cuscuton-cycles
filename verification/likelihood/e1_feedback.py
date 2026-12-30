#!/usr/bin/env python3
"""Re-shoot the E1_1 background at the constrained V9 Planck + DESI profile.

Only one calibration, before the first cycle. The charge is updated after
each cycle; the potential, matter source and kinetic exponent are not.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from . import e1_posterior as fit
    from . import radiation_feedback as feedback
else:
    import e1_posterior as fit
    import radiation_feedback as feedback

import numpy as np

from cuscuton_common import require

pivot = feedback.pivot
OUTPUT = fit.engine.OUTPUT.with_name("e1_feedback.json")


def profile(samples):
    """Use the preselected constrained profile, not a point chosen from the chains."""
    record = json.loads(samples.with_suffix(".json").read_text())
    require(record["samples_sha256"] == hashlib.sha256(samples.read_bytes()).hexdigest()
            and record["calibration_sha256"] == hashlib.sha256(fit.calibration.OUTPUT.read_bytes()).hexdigest(),
            "Different E1 samples or calibration")
    require(record["results"][0]["data"] == "planck_desi" and tuple(record["block_order"]) == fit.v9.BLOCKS
            and record["derived_order"][0] == "h" and tuple(record["bounds"]) == fit.engine.NAMES,
            "Unexpected E1 profile layout")
    with np.load(samples, allow_pickle=False) as data:
        q = data["profile_points"][1]
        row = data["profile_blocks"][1]
        h = data["profile_derived"][1, 0]
    require(fit.allowed(q), "Profile does not meet the E1 calibration prior")
    score = float(sum(row[fit.v9.BLOCKS.index(b)] for b in fit.v9.used_blocks("planck_desi")))
    require(abs(score - record["results"][0]["constrained_profile_chi2"]) < 1e-7, "Different profile")
    par = dict(H0=100 * h, omega_b_h2=q[1], omega_c_h2=q[2], n_s=q[3],
               A_gamma_1e9=fit.amplitude(q), tau=q[5], cal=q[6])
    return par, score


def compute(samples):
    import camb

    par, score = profile(samples)
    cycles = json.loads(pivot.closure.OUTPUT.read_text())
    prior = json.loads(fit.calibration.OUTPUT.read_text())
    require(cycles["point"] == prior["point"] == pivot.POINT and camb.__version__ == prior["camb"]
            and prior["release_start_ln_a"] == feedback.RELEASE, "Incompatible feedback inputs")
    point = json.loads(feedback.bridge.OUTPUT.read_text())["points"][pivot.POINT]
    pair = {"model": feedback.MODEL, "mnu_eV": pivot.MASS, "mixed": {"parameters": par}}
    phase = cycles["phase_start"]
    row = pivot.closure.close(point, pair, phase, feedback.RELEASE)
    power, _ = pivot.trajectory(point, row, phase, par)
    shift, g = pivot.calibrate(power, par["n_s"], par["A_gamma_1e9"] * 1e-9, pivot.DEPTH)
    g_prior = float(fit.calibration.g(par["n_s"], par["A_gamma_1e9"]))
    require(abs(g / g_prior - 1) < 1e-4, "Fixed-background prior inaccurate at the profile")
    base, _, _ = pivot.fitted_cycle(point, row, phase, par)
    result = feedback.sequence(1.0, setup=(base, point, shift), cycles=3)
    return {"point": pivot.POINT, "data": "planck_desi", "parameters": par, "chi2_profile": score,
            "initial_background": row, "delta": shift, "g_prior": g_prior, "g_direct": g,
            "g_direct_at_most_one": bool(g <= 1), "cycles": result["cycles"],
            "note": "Constrained V9 profile; no likelihood or parameter updates between cycles. "
                    "Discrete injections at the bounces, not a continuous quantum stress tensor."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=fit.engine.OUTPUT.with_suffix(".npz"))
    args = parser.parse_args()
    OUTPUT.write_text(json.dumps(compute(args.samples), indent=2, allow_nan=False) + "\n")
