"""One random-phase V5 ensemble, transported without resetting at later slices.

This is the linear two-fluid V5 approximation from the post-50-cycle state.
The total comoving curvature uses V6's momentum constraint, not V6 initial data.
"""
from __future__ import annotations

import json
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

if __package__:
    from . import e1_screen as screen
else:
    import e1_screen as screen

from cuscuton_common import require

region = screen.region
v5 = region.v5
OUTPUT = screen.OUTPUT.with_name("e1_transport.json")
SURFACES = (10., 7., 5., 3., 2., 1., .5, .25, .125)
# V5 neglects high-density corrections here: x = 3 H^2, in units of H_in.
H = tuple(math.sqrt(x / SURFACES[0]) for x in SURFACES) + (0., -6., -12.)


def restore(source):
    """Use the archived profile and outgoing state, not a new radiation injection."""
    pivot = screen.modes.pivot
    record, last = source["profile"], source["matched_trajectory"][-1]
    row = record["initial_background"]
    require(last["bounce"] == 50 and source["scale"] == .08 and
            math.isclose(row["x_s_over_x0"], source["scale"]), "Unexpected screening run")
    point = region.bridge.read_json(region.bridge.OUTPUT)["points"]["E1_1"]
    base, _, _ = pivot.fitted_cycle(point, row, source["pair_check"]["phase"], record["parameters"])
    q = last["Q"] + last["carried_Q"]
    model = screen.ExitModel(base, last["outgoing"], q)
    hot, _ = model.run(model.out, "density", lambda s, _: s[5] - 20, 1)
    thermal = math.exp(hot[2] + 4 * hot[5]) - q
    model.ref["N_today"] += math.log(thermal / point["thermal_charge"]) / 4
    require(abs(region.v8.DNEFF_PER_RATIO * q / thermal - source["after_50"]["delta_N_eff"]) < 1e-10,
            "Wrong outgoing bath")
    return region.model_entry(model, SURFACES[0]), model.ref["N_today"]


def curvatures(y, entry):
    """Two canonical columns, each with the fluid perturbations it has sourced."""
    _, v, h, n = y[:4]
    rr = entry["rho_r"] * np.exp(-4 * n)
    rm = entry["rho_m"] * np.exp(-3 * n)
    u, z, _, qr, _, qm = y[4:].reshape(6, 2, -1)
    scalar = z - h * u / v
    total = z - h * (v * u + qr + qm) / (v * v + 4 * rr / 3 + rm)
    # Uniform phase on the initial canonical unit circle.
    return np.sqrt(np.mean(np.square([scalar, total]), axis=1))


def transport(entry, k):
    """k means k/(a_in H_in); no new physical scale or covariance at any event."""
    def rhs(_tau, y):
        phi, v, h, n = y[:4]
        slope = entry["potential"](phi)[1]
        rr, rm = entry["rho_r"] * math.exp(-4 * n), entry["rho_m"] * math.exp(-3 * n)
        dh = -(v * v / 2 + 2 * rr / 3 + rm / 2) / (1 + 2 * math.exp(-3 * h * h / entry["w"]))
        rates, _ = v5.fluid_rates(h, (k * math.exp(-n))**2, v, slope, rr, rm, y[4:].reshape(6, 2))
        dy = np.r_[v, -3 * h * v - slope, dh, h, np.ravel(rates)]
        return dy / math.sqrt(h * h + 1 + abs(dh) / 4)

    def event(target):
        def cross(_tau, y):
            return y[2] - target
        cross.direction = -1
        cross.terminal = target == H[-1]
        return cross

    norm = v5.cuscuton_frame_norm(k**2, entry["v"], 1.)
    y0 = np.r_[entry["phi"], entry["v"], 1., 0., (np.eye(6, 2) / norm).ravel()]
    sol = solve_ivp(rhs, (0, 300), y0, events=[event(h) for h in H[1:]], method="DOP853",
                    dense_output=True, rtol=1e-10, atol=1e-14, max_step=.05)
    require(sol.status == 1 and all(len(s) == 1 for s in sol.y_events), "Missing turnaround slice")
    slices = np.vstack([y0, *sol.y_events]).T
    rms = curvatures(slices, entry)
    ratios = rms / rms[:, :1]
    # Repeat V5's 4001-point time mesh and three events. Also check finer
    # sampling and the adaptive steps, which resolve the high-k oscillations.
    t = np.linspace(0., sol.t[-1], 16001)
    times = np.r_[t, sol.t, *sol.t_events]
    path = sol.sol(times)
    gains = curvatures(path, entry) / rms[:, :1]
    result = {"k_over_a_in_H_in": k, "delta_N": slices[3].tolist(),
              "V5_mesh_peak": float(max(gains[0, :len(t):4].max(), ratios[0, -3:].max()))}
    for i, label in enumerate(("scalar", "total")):
        j = int(np.argmax(gains[i]))
        result[label] = {"initial_rms": float(rms[i, 0]), "ratios": ratios[i].tolist(),
                         "path_max": float(gains[i, j]), "H_at_max": float(path[2, j])}
    return result


def compute():
    source = region.bridge.read_json(screen.OUTPUT)
    entry, today = restore(source)
    standard = source["after_50"]["V5"][-1]
    require(standard["x_over_x_s"] == 10. and abs(standard["N_after_today"] - (entry["N"] - today)) < 1e-7,
            "Different V5 entry")
    rows = [transport(entry, k) for k in region.K_V5]
    drift = max(abs(r["V5_mesh_peak"] - p) for r, p in zip(rows, standard["path_peaks"], strict=True))
    require(drift < 1e-5, "V5 mesh mismatch")
    peaks = {}
    for name in ("scalar", "total"):
        trial = minimize_scalar(lambda k: -transport(entry, k)[name]["path_max"],
                                bounds=(.1, 3.), method="bounded", options={"xatol": .001})
        require(trial.success, "Unresolved local peak")
        peaks[name] = {"k_over_a_in_H_in": float(trial.x), "peak": float(-trial.fun)}
    return {"scale": source["scale"], "N_today": today, "entry_N_after_today": entry["N"] - today,
            "x_over_x_s_expansion": SURFACES, "H_over_H_in": H, "max_abs_V5_mesh_error": drift,
            "local_peaks": peaks, "rows": rows,
            "scope": "Matched-angle trajectory after bounce 50. One canonical scalar ensemble at x=10 x_s, "
                     "zero initial fluid perturbations. Both rms ratios use their own entry amplitude. "
                     "V5 perfect fluids, not an adiabatic V6 mode. Local search over 0.1 < k/(a_in H_in) < 3."}


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(compute(), indent=2, allow_nan=False) + "\n")
