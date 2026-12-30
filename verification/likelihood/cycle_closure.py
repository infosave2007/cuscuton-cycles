#!/usr/bin/env python3
"""Can the fitted E1_1 densities be reached in one V7 background trajectory?

Two illustrative thermal histories with the same comoving entropy endpoints.
CAMB supplies the massive neutrino density, not the pressure of the hot plasma.
No perturbations are evolved here. This is a shooting test, not a prediction.
"""

from __future__ import annotations

import json
import math

if __package__:
    from . import joint_radiation as joint
else:
    import joint_radiation as joint

import numpy as np
from scipy.interpolate import CubicSpline

from cuscuton_common import require

fit = joint.fit
v8 = fit.v8
v7 = v8.v7
v4 = v8.v4
OUTPUT = joint.OUTPUT.with_name("cycle_closure.json")


class Bath:
    """d ln(a^4 rho_bath)/d ln a; the unmodulated Q is excluded."""

    def __init__(self, camb_background, gain, start, delta):
        self.log_gain, self.start = math.log(gain), start
        # ln(a/a0)=-18 is after the trial release, well before equality.
        # Group ordinary neutrinos with photons, not with the dust source.
        grid = np.linspace(-18, 4, 441)
        rho = camb_background.get_background_densities(np.exp(grid))
        bath = 1 + (rho["nu"] + rho["neutrino"]) / rho["photon"]
        self.rel = 1 + joint.C * joint.STANDARD
        # CAMB includes the massless extra species in "neutrino".
        require(abs(bath[0] - self.rel - joint.C * delta) < 1e-8, "CAMB radiation content mismatch")
        self.mass = CubicSpline(grid, np.log(self.rel + bath - bath[0]))
        self.slope = self.mass.derivative()
        self.tail = float(self.slope(grid[-1]))

    def rate(self, n):
        if n < self.start:
            return 0.0
        if n < -18:
            # Smoothstep in log charge. Only its integral is fixed by V7.
            width = -18 - self.start
            u = (n - self.start) / width
            return self.log_gain * 6 * u * (1 - u) / width
        if n <= 4:
            return float(self.slope(n))
        # Match charge and slope to A+B*a (relativistic species + dust).
        return self.tail / (self.tail + (1 - self.tail) * math.exp(4 - n)) if self.tail > 0 else 0.0


class ThermalCycle(v7.Background):
    """Background only: enforce the same plasma pressure in energy and Hdot."""

    def __init__(self, ref, bath):
        super().__init__(ref)
        self.bath = bath
        self.potential = v4.make_periodic_hbb_potential(V_DE=ref["params"]["V_DE"], c_de=ref["c_de"])

    def background(self, y, branch, sign=1.0):
        b = super().background(y, branch, sign)
        charge = self.ref["rho_r0"] * math.exp(-4 * b["N"])
        trace = max(b["rr"] - charge, 0.0) * self.bath.rate(b["N"] - self.ref["N_today"])
        # rho_bath - 3p_bath = trace. Q remains traceless.
        b["trace"] = trace
        if trace:
            b["Hdot"] *= 1 - trace / (3 * b["P"])
            b["P"] -= trace / 3
        return b

    def flow(self, y, branch, sign=1.0):
        b, rates, wd = super().flow(y, branch, sign)
        change = b["H"] * b["trace"]
        rates[2] += change if branch == "bounce" else change / b["rr"]
        return b, rates, wd + change / (2 * b["W2"])


def close(point, pair, phase, start):
    """Shoot for H0 and omega_cb at the measured photon temperature."""
    import camb

    model, mass = pair["model"], pair["mnu_eV"]
    par = pair["mixed"]["parameters"]
    p = np.array([par[k] for k in joint.PARAMETERS if k in par])
    h, delta = p[0] / 100, point["delta_N_eff_total"]
    options = joint.background_options(point, mass)
    late = fit.late_solution(model, p, 1, **options)
    require(joint.min_density(late) > 0, "Effective density crosses zero; cannot use PPF")
    de = fit.ppf_table(late)
    camb_bg = camb.get_background(fit.camb_params(p, de, mnu=mass, nnu=joint.STANDARD + delta))
    match = joint.thermal_matching.compare(point)
    bath = Bath(camb_bg, match["thermal_charge_gain"], start, delta)
    unit = v8.today_x(1.0) * (v4.E_B_BENCH_GEV / point["E_b_GeV"])**4
    x0 = unit * h**2
    s = math.exp(par.get("ln_x_s_over_x0", math.log(1e-3)))
    matter = unit * (p[1] + p[2])
    photon = unit * match["omega_gamma_h2"]
    n0 = math.log(point["thermal_charge"] * math.exp(bath.log_gain) / (photon * bath.rel)) / 4
    plasma = photon * (math.exp(bath.mass(0)) + joint.C * delta)
    scalar = x0 * (1 - 2 * s * math.expm1(-1 / s)) - matter - plasma
    params = dict(c_gam_r=point["c_gam_r"], f_mat=point["f_mat"], V_DE=x0 * late["V_DE_over_x0"])
    ref = dict(phi=phase, params=params, x_s=s * x0, c_de=abs(par.get("c_de", 1.3)), E_b_GeV=point["E_b_GeV"],
               rho_r0=point["charge_injected_each_bounce"], N_today=n0)
    previous = None
    for _ in range(8):
        cycle = ThermalCycle(ref, bath)
        initial, _ = cycle.leave_bounce()
        y, path = cycle.run(initial, "density", lambda y, b: y[5] - n0, 1, max_step=0.05)
        b = cycle.background(y, "density")
        errors = np.array([b["rm"] / matter, (b["V"] + b["v"]**2 / 2) / scalar]) - 1
        if max(abs(errors)) < 1e-6:
            break
        params["f_mat"] /= 1 + float(errors[0])
        # Use a secant after fixing the matter source: with strong screening
        # the scalar density is not proportional to the potential amplitude.
        x, r = math.log(params["V_DE"]), math.log1p(errors[1])
        step = r if previous is None else r * (x - previous[0]) / (r - previous[1])
        if abs(errors[0]) < 1e-6:
            previous = (x, r)
        params["V_DE"] = math.exp(x - step)
    else:
        raise RuntimeError(f"Shooting failed: {errors}")
    require(abs(b["rr"] / plasma - 1) < 1e-5, "Thermal charge drift")
    require(abs(3 * b["H"]**2 / x0 - 1) < 1e-5, "H0 drift")
    # Compare H, not a separately profiled sound horizon. Use the full
    # Friedmann trajectory here, not the PPF table supplied to CAMB.
    n = path[:, 5] - n0
    log_h = [math.log(cycle.background(row, "density")["H"]) for row in path]
    z = np.array([0, 0.3, 0.51, 0.71, 0.93, 1.32, 1.49, 2.33, 10, 100, 1090, 3400, 1e5])
    ratios = np.exp(CubicSpline(n, log_h)(-np.log1p(z))) / math.sqrt(x0 / 3)
    gap = ratios * p[0] / camb_bg.hubble_parameter(z) - 1
    require(max(abs(gap)) < 1e-3, "H(z) mismatch between the fitted and evolved backgrounds")
    freeze = float(np.interp(35.0, path[:, 5], path[:, 0]))
    require(abs(freeze - point["phi_freeze"]) < 1e-5, "Frozen field drift")
    _, end = cycle.full()
    phase_error = float(end[0] % v7.PERIOD - phase)
    require(abs(phase_error) < v4.RETURN_PHASE_TOL, "Bounce phase did not return")
    return {"model": model, "mnu_eV": mass, "release_start_ln_a": start, "N_today": n0,
            "c_de": ref["c_de"], "x_s_over_x0": s, "H0_target": par["H0"], "phi_freeze": freeze, **params,
            "f_mat_over_original": params["f_mat"] / point["f_mat"], "dN_total": float(end[5]),
            "phase_error": phase_error, "relative_error_cb": float(errors[0]), "relative_error_scalar": float(errors[1]),
            "relative_error_plasma": b["rr"] / plasma - 1, "z": z.tolist(), "H_over_CAMB_minus_one": gap.tolist()}


def compute():
    import camb

    record = json.loads(joint.OUTPUT.read_text())
    require(camb.__version__ == record["camb"], "CAMB version mismatch")
    point = json.loads((joint.ROOT / "vmf_comparison.json").read_text())["points"]["E1_1"]
    phase = v8.v6.reference_cycle()["phi"]
    rows = [close(point, pair, phase, start) for pair in record["pairs"] if pair["point"] == "E1_1"
            for start in (-35, -31)]
    return {"point": "E1_1", "phase_start": phase, "release_end_ln_a": -18,
            "note": "Fitted background only, two trial thermal histories, no perturbations or physical plasma EOS.",
            "rows": rows}


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(compute(), indent=2, allow_nan=False) + "\n")
