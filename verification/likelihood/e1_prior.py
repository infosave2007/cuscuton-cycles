#!/usr/bin/env python3
"""Fixed-background g<=1 calibration for the weak E1_1 fit.

The vectorized lookup only reads e1_prior.json. Regenerate with this script
in the CAMB environment used for pivot_closure.py. The one-dimensional
interpolation assumes fixed Q and the V7 photon response, not a new cycle
or short-wave production calculation at each likelihood point.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

OUTPUT = Path(__file__).resolve().parents[1] / "data" / "e1_prior.json"
NS_MIN, NS_MAX = 0.93, 0.99


def _spline(rows):
    # Increasing delta lowers n_s and raises P_chi. Invert only a monotone branch.
    data = np.array([[r["n_s"], r["delta"], r["power"][1]] for r in rows[::-1]])
    ns, shift, power = data.T
    if not (np.isfinite(data).all() and ns[0] <= NS_MIN < NS_MAX <= ns[-1] and np.all(power > 0)
            and np.all(np.diff(ns) > 0) and np.all(np.diff(shift) < 0) and np.all(np.diff(power) < 0)):
        raise ValueError("Non-monotone or incomplete E1 calibration")
    return PchipInterpolator(ns, np.column_stack((shift, np.log(power))), extrapolate=False)


@lru_cache(maxsize=1)
def _lookup():
    data = json.loads(OUTPUT.read_text())
    if (data["point"], data["model"], data["mnu_eV"]) != ("E1_1", "benchmark", 0.06):
        raise ValueError("Expected the weak E1_1 trajectory at 0.06 eV")
    return _spline(data["nodes"])


def _values(ns):
    ns = np.asarray(ns, dtype=float)
    return _lookup()(np.where((NS_MIN <= ns) & (ns <= NS_MAX), ns, np.nan))


def evaluate(ns, A_gamma_1e9):
    """Return (g, delta) with NumPy broadcasting. Invalid g values are NaN."""
    values = _values(ns)
    a = np.asarray(A_gamma_1e9, dtype=float)
    a = np.where(np.isfinite(a) & (a > 0), a, np.nan)
    coupling = 4 * np.sqrt(a * 1e-9 / np.exp(values[..., 1]))
    return coupling, np.broadcast_to(values[..., 0], np.shape(coupling))[()]


def g(ns, A_gamma_1e9):
    """Photon calibration, not the total-radiation response diluted by Q."""
    return evaluate(ns, A_gamma_1e9)[0]


def delta(ns):
    """Shift of the kinetic exponent; NaN outside the calibrated tilt range."""
    return _values(ns)[..., 0][()]


def allowed(ns, A_gamma_1e9):
    """Project cut and V7 calibration bracket. Negative delta is diagnostic only."""
    coupling, shift = evaluate(ns, A_gamma_1e9)
    return (coupling > 0) & (coupling <= 1) & (shift >= 0) & (shift <= 0.03)


def _measure(power, shift, depth):
    values = [power(q, shift, depth) for q in (-1, 0, 1)]
    return {"delta": shift, "n_s": 1 + math.log(values[2] / values[0]) / 2, "power": values}


def _errors(spline, rows):
    """Direct mode solutions supply both the independent tilt and true power."""
    estimate = spline([r["n_s"] for r in rows])
    shift = np.array([r["delta"] for r in rows])
    power = np.array([r["power"][1] for r in rows])
    return {"max_abs_delta": float(np.max(np.abs(estimate[:, 0] - shift))),
            "max_relative_g": float(np.max(np.abs(np.sqrt(power / np.exp(estimate[:, 1])) - 1)))}


def compute():
    if __package__:
        from . import pivot_closure as pivot
    else:
        import pivot_closure as pivot
    import camb
    from cuscuton_common import require

    cycles = json.loads(pivot.closure.OUTPUT.read_text())
    fits = json.loads(pivot.joint.OUTPUT.read_text())
    archive = json.loads(pivot.OUTPUT.read_text())
    require(camb.__version__ == fits["camb"] == archive["camb"] and
            cycles["point"] == pivot.POINT == archive["point"] and archive["mnu_eV"] == pivot.MASS,
            "Incompatible pivot inputs")
    point = json.loads((pivot.joint.ROOT / "vmf_comparison.json").read_text())["points"][pivot.POINT]
    anchor, = (r for r in archive["rows"] if r["model"] == "benchmark")
    pair, = (p for p in fits["pairs"] if p["point"] == pivot.POINT and p["model"] == "benchmark"
             and p["mnu_eV"] == pivot.MASS)
    par = pair["mixed"]["parameters"]
    start = anchor["release_start_ln_a"]
    row, = (r for r in cycles["rows"] if r["model"] == "benchmark" and r["mnu_eV"] == pivot.MASS
            and r["release_start_ln_a"] == start)
    phase = cycles["phase_start"]
    power, checks = pivot.trajectory(point, row, phase, par)
    depth = pivot.DEPTH
    grid = [i * 0.0015 for i in range(-2, 21)]
    nodes = [_measure(power, d, depth) for d in grid]
    spline = _spline(nodes)
    amplitude = anchor["A_gamma"]
    edge = brentq(lambda n: spline(n)[1] - math.log(16 * amplitude), NS_MIN, NS_MAX)
    targets = [NS_MIN, anchor["n_s"], edge, NS_MAX]
    shifts = [float(spline(n)[0]) for n in targets]
    midpoints = [_measure(power, (lo + hi) / 2, depth) for lo, hi in zip(grid, grid[1:])]
    probes = [_measure(power, d, depth) for d in shifts]
    deep = [_measure(power, d, pivot.DEEP) for d in shifts]
    controls = []
    # Stress-test a wider range of weak backgrounds without changing E_b,
    # the injected charge, c_r, or the entropy profile. Re-shoot both sources.
    for sign in (-1, 1):
        trial = dict(par, H0=par["H0"] + sign * 2, omega_c_h2=par["omega_c_h2"] - sign * 0.003)
        new = pivot.closure.close(point, dict(pair, mixed={"parameters": trial}), phase, start)
        other, info = pivot.trajectory(point, new, phase, trial)
        direct = [_measure(other, d, depth) for d in shifts]
        controls.append({"H0": trial["H0"], "omega_c_h2": trial["omega_c_h2"], "V_DE": new["V_DE"],
                         "f_mat": new["f_mat"], **info, "probes": direct, **_errors(spline, direct)})
    errors = _errors(spline, midpoints + probes)
    require(errors["max_relative_g"] < 1e-4 and errors["max_abs_delta"] < 2e-6,
            f"Interpolation failed: {errors}")
    require(abs(edge - anchor["n_s_at_g_one"]) < 1e-5, "Pivot g=1 threshold changed")
    return {"point": pivot.POINT, "model": "benchmark", "mnu_eV": pivot.MASS, "camb": camb.__version__,
            "release_start_ln_a": start, "H0": par["H0"], "omega_c_h2": par["omega_c_h2"], **checks,
            "pivot_inv_Mpc": pivot.v7.K_PIVOT, "log_k_over_pivot": [-1, 0, 1],
            "n_s_range": [NS_MIN, NS_MAX], "vacuum_depth": depth, "deep_depth": pivot.DEEP,
            "A_gamma_1e9": amplitude * 1e9, "n_s_at_g_one": edge,
            "n_s_at_g_one_minus_pivot": edge - anchor["n_s_at_g_one"],
            "nodes": nodes, "midpoints": midpoints, "probe_targets": targets, "probes": probes,
            "interpolation": errors, "deep_probes": deep, "deep_errors": _errors(spline, deep),
            "background_controls": controls,
            "note": "Fixed weak E1_1 background. PCHIP in n_s for delta and ln P_chi; g=4 sqrt(A_gamma/P_chi). "
                    "Negative delta only extends the numerical check. Errors are sampled, not uniform bounds."}


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(compute(), indent=2, allow_nan=False) + "\n")
