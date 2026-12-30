"""Incident short waves for the finite-band E1_1 backreaction experiment.

Use V7's graviton and chi vacua and the V8 *test field* phi control, not
the constrained scalar pair (whose local second-order stress is not given).
The initial state at the matching surface is shared between cycles.
"""
from __future__ import annotations

import argparse
import json
import math
from multiprocessing import get_context
from pathlib import Path

import numpy as np

if __package__:
    from . import e1_feedback as fitted
else:
    import e1_feedback as fitted

from cuscuton_common import require

feedback, pivot = fitted.feedback, fitted.pivot
v7, v8 = pivot.v7, pivot.v8
OUTPUT = fitted.OUTPUT.with_name("e1_modes.json")
LEFT = -0.94  # all 176 modes have already entered by this field position
CHANNELS = ("phi", "gravitons", "chi")


def setup(scale=None, h0=None):
    record = json.loads(fitted.OUTPUT.read_text())
    point = json.loads(feedback.bridge.OUTPUT.read_text())["points"][pivot.POINT]
    phase = record["cycles"][0]["phase"]
    if scale is not None:
        # 'strong_screening' selects the variable-scale solver, not a lower
        # bound on the scale. Keep the seven fitted observables fixed.
        par = dict(record["parameters"], c_de=1.3, ln_x_s_over_x0=math.log(scale))
        if h0 is not None:
            par["H0"] = h0
        pair = dict(model="strong_screening", mnu_eV=pivot.MASS, mixed={"parameters": par})
        row = pivot.closure.close(point, pair, phase, feedback.RELEASE)
        power, _ = pivot.trajectory(point, row, phase, par)
        delta, g = pivot.calibrate(power, par["n_s"], par["A_gamma_1e9"]*1e-9, pivot.DEPTH)
        record = dict(parameters=par, initial_background=row, delta=delta, g_direct=g)
    base, _, _ = pivot.fitted_cycle(point, record["initial_background"], phase, record["parameters"])
    return base, point, record


def mass(x):
    """V'' and V''' of the periodic trough, neglecting the ~1e-111 plateau here."""
    w = math.pi / v7.PERIOD
    a = 2 * v7.WELL
    u = a * math.sin(w*x)**2
    p = a * w * math.sin(2*w*x)
    pp = 2 * a * w**2 * math.cos(2*w*x)
    e = 0.25 * math.exp(-u)
    return e * (pp - p*p), e * (p**3 - 3*p*pp - 4*w*w*p)


def grid(mesh='base'):
    grav, chi, _ = feedback.bridge.inputs()
    result = {}
    for key, d in zip(CHANNELS, (grav["phi_quanta"], grav, chi)):
        ks = np.array(d["k_over_a_bounce"])
        if mesh == "fine":
            ks = np.sort(np.r_[ks, np.sqrt(ks[:-1] * ks[1:])])
        if mesh == "extended":
            ks = np.r_[ks, ks[-1] * (ks[-1] / ks[-2])**np.arange(1, 4)]
        result[key] = ks.tolist()
    return result


def incident(job):
    """Integrate the rescaled complex field and momentum to phi = period + LEFT."""
    name, kb, depth_factor = job
    k = kb * math.exp(END[5])

    def rate(y, b):
        if name == "phi":
            return max(abs(b["v"]), math.sqrt(abs(mass(y[0])[0])))
        bp = v7.kinetic_factor(y[0], DELTA)[1] if name == "chi" else 0.
        return max(abs(b["H"]), abs(b["H"] + bp * b["v"]))

    depth = (v8.PHI_DEPTH if name == "phi" else v7.QUANTA_DEPTH) * depth_factor
    branch, y = v7.wave_start(MODEL, TRACE, k, depth, rate)
    require(y[0] < v7.PERIOD + LEFT, "Mode not yet in vacuum at the matching surface")

    def pump(phi, b):
        bp = v7.kinetic_factor(phi, DELTA)[1] if name == "chi" else 0.
        return b["H"] + b["v"] * bp

    def extra(s, b, _W, _wd):
        u, z, p, q = s[6:10]
        w = k * math.exp(-s[5])
        r = w + mass(s[0])[0] / w if name == "phi" else w
        B = pump(s[0], b)
        return [B*u + w*p, B*z + w*q, -B*p - r*u, -B*q - r*z]

    shift = 0. if name == "phi" else pump(y[0], MODEL.background(y, branch, -1)) * math.exp(y[5]) / k
    start = np.r_[y, 1., 0., -shift, -1.]
    final, _ = MODEL.run(start, branch, lambda s, b: s[0] - v7.PERIOD - LEFT, 1, -1.,
                         extra, (1e-11,)*4)
    u, z, p, q = final[6:]
    norm = float(z*p - u*q)
    require(abs(norm - 1) < 1e-4, "Incident wave normalization error")
    return {"channel": name, "k": kb, "start": float(y[0] - v7.PERIOD), "mode": final[6:].tolist(),
            "norm": norm, "v": float(final[1]), "N": float(final[5] - END[5])}


def prepare(scale=None, h0=None):
    global MODEL, TRACE, END, DELTA
    base, point, record = setup(scale, h0)
    initial, _ = feedback.inject(base.bounce_background(base.ref["phi"]), base.ref["rho_r0"])
    MODEL, _, _ = feedback.reheat(base, initial, base.ref["rho_r0"], point["thermal_charge"])
    TRACE, END = MODEL.full()
    DELTA = record["delta"]


def compute(jobs, depth_factor=1., mesh="base", scale=None, h0=None):
    tasks = [(name, k, depth_factor) for name, ks in grid(mesh).items() for k in ks]
    with get_context("spawn").Pool(jobs, initializer=prepare, initargs=(scale, h0)) as pool:
        rows = []
        for i, result in enumerate(pool.imap(incident, tasks), 1):
            rows.append(result)
            if i % 20 == 0 or i == len(tasks):
                print("incident", i, "/", len(tasks), flush=True)
    delta = setup(scale, h0)[2]["delta"] if scale is not None else json.loads(fitted.OUTPUT.read_text())["delta"]
    return {"phi_match": LEFT, "depth_factor": depth_factor, "delta": delta, "modes": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--depth", type=float, default=1.)
    parser.add_argument("--mesh", choices=("base", "fine", "extended"), default="base")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compute(args.jobs, args.depth, args.mesh), indent=2, allow_nan=False) + "\n")
