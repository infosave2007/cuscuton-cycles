#!/usr/bin/env python3
"""Calibrate the V7 chi spectrum to the mixed E1_1 fits on their closed backgrounds.

Uses the archived shooting parameters, not a new likelihood fit. The photon
response and Q injection are held fixed; no plasma perturbations or feedback
of the retuned short-wave spectrum on the cycle are included.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache

if __package__:
    from . import cycle_closure as closure
else:
    import cycle_closure as closure

import numpy as np
from scipy.optimize import brentq

from cuscuton_common import require

joint, fit = closure.joint, closure.fit
v4, v7, v8 = closure.v4, closure.v7, closure.v8
OUTPUT = closure.OUTPUT.with_name("pivot_closure.json")
POINT, MASS = "E1_1", 0.06
K = (0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
SHALLOW, DEPTH, DEEP = 300.0, 1000.0, 2000.0


def fitted_cycle(point, row, phase, par):
    """Restore the fitted ThermalCycle, including its own c_de, x_s and neutrino bath."""
    import camb

    require(row["H0_target"] == par["H0"] and row["c_de"] == abs(par.get("c_de", 1.3)) and
            math.isclose(row["x_s_over_x0"], math.exp(par.get("ln_x_s_over_x0", math.log(1e-3)))),
            "Shooting and mixed fit parameters disagree")
    p = np.array([par[k] for k in joint.PARAMETERS if k in par])
    late = fit.late_solution(row["model"], p, 1, **joint.background_options(point, MASS))
    delta = point["delta_N_eff_total"]
    bg = camb.get_background(fit.camb_params(p, fit.ppf_table(late), mnu=MASS, nnu=joint.STANDARD + delta))
    gain = joint.thermal_matching.compare(point)["thermal_charge_gain"]
    bath = closure.Bath(bg, gain, row["release_start_ln_a"], delta)
    x0 = v8.today_x(par["H0"] / 100) * (v4.E_B_BENCH_GEV / point["E_b_GeV"])**4
    n0 = row["N_today"]
    ref = dict(params={k: row[k] for k in ("V_DE", "f_mat", "c_gam_r")}, c_de=row["c_de"],
               phi=phase, rho_r0=point["charge_injected_each_bounce"], E_b_GeV=point["E_b_GeV"],
               x_s=row["x_s_over_x0"] * x0, N_today=n0, k0=math.sqrt(x0 / 3) * math.exp(n0))
    model = closure.ThermalCycle(ref, bath)
    trace, end = model.full()
    error = float(end[0] % v7.PERIOD - phase)
    require(abs(error) < v4.RETURN_PHASE_TOL and abs(error - row["phase_error"]) < 1e-8 and
            abs(end[5] - row["dN_total"]) < 1e-5, "Fitted cycle did not return")
    return model, trace, end


class WaveWindow(closure.ThermalCycle):
    """Use the old bath on contraction, the early V7 fluid after the next bounce."""

    def __init__(self, cycle, bounce_N):
        super().__init__(cycle.ref, cycle.bath)
        self.bounce_N = bounce_N
        self.max_N = 0.0

    def background(self, y, branch, sign=1.0):
        if sign < 0:
            return super().background(y, branch, sign)
        # Only the contracting part of the trace supplies initial data.
        # Positive-sign integration follows the next bounce.
        b = v7.Background.background(self, y, branch, sign)
        b["trace"] = 0.0
        self.max_N = max(self.max_N, float(b["N"] - self.bounce_N))
        require(self.max_N < self.ref["N_today"] + self.bath.start, "Wave exit overlaps entropy release")
        return b


def trajectory(point, row, phase, par):
    model, trace, end = fitted_cycle(point, row, phase, par)
    window = WaveWindow(model, end[5])
    ref = model.ref
    error = float(end[0] % v7.PERIOD - phase)
    # k/a at the *next* bounce. V7 chi_power applies exp(end[5]) internally.
    pivot = v7.K_PIVOT * ref["k0"] / v7.physical_scales(ref)["k0_inv_Mpc"]

    @lru_cache(maxsize=None)
    def power(log_ratio, shift, depth=DEPTH):
        born, after = v7.chi_power(pivot * math.exp(log_ratio), shift, trace, end, window, depth)
        require(after > 0 and abs(after / born - 1) < 1e-6, "Long chi mode changed across the bounce")
        return after

    return power, {"phase_error": error, "dN_total": float(end[5]), "k_pivot_at_bounce": pivot}


def tilt(power, shift, depth=DEPTH, step=1.0):
    """Same centered log secant as V7, but targeted to this branch's fitted tilt."""
    return 1 + math.log(power(step, shift, depth) / power(-step, shift, depth)) / (2 * step)


def calibrate(power, ns, amplitude, depth):
    shift = brentq(lambda d: tilt(power, d, depth) - ns, 0.0, 0.03, xtol=1e-7)
    require(abs(tilt(power, shift, depth) - ns) < 1e-6, "Unresolved pivot tilt")
    # The CAMB initial vector has zeta_gamma=1. The power in *photons*
    # is (g/4)^2 P_chi, without dilution by the unmodulated charge Q.
    g = 4 * math.sqrt(amplitude / power(0, shift, depth))
    return shift, g


def spectrum(power, ns, amplitude):
    shift, g = calibrate(power, ns, amplitude, DEPTH)
    other_shift, other_g = calibrate(power, ns, amplitude, SHALLOW)
    # At fixed amplitude g=1 gives a local boundary, not a constraint on n_s.
    edge = brentq(lambda d: math.log(power(0, d, DEPTH) / (16 * amplitude)), 0.0, 0.03, xtol=1e-7)
    grid = [math.log(k / v7.K_PIVOT) for k in K]
    chi = [power(q, shift, DEPTH) for q in grid]
    shape = [(g / 4)**2 * value / (amplitude * math.exp((ns - 1) * q)) - 1 for q, value in zip(grid, chi)]
    drift = max(abs(power(q, shift, SHALLOW) / value - 1) for q, value in zip(grid, chi))
    require(drift < 1e-3 and abs(other_g / g - 1) < 1e-3 and abs(other_shift - shift) < 1e-4 and
            (other_g <= 1) == (g <= 1), "Dependence on the vacuum start")
    pivot = power(0, shift, DEPTH)
    half = tilt(power, shift, step=0.5)
    require(abs(half - ns) < 1e-4, "Dependence on the tilt interval")
    deeper = tilt(power, shift, DEEP)
    ratio = power(0, shift, DEEP) / pivot
    require(abs(ratio - 1) < 1e-5 and abs(deeper - ns) < 1e-5, "Unresolved deep vacuum start")
    running = math.log(power(2, shift, DEPTH) * power(-2, shift, DEPTH) / pivot**2) / 4
    return {"n_s": ns, "A_gamma": amplitude, "kinetic_exponent_shift_delta": shift,
            "chi_power_at_pivot": pivot, "modulation_g": g, "passes_g": g <= 1,
            "n_s_at_g_one": tilt(power, edge), "n_s_recovered": tilt(power, shift), "n_s_half_step": half,
            "n_s_deep": deeper, "deep_power_over_main": ratio, "running": running,
            "chi_power": chi, "gamma_over_power_law_minus_one": shape,
            "max_abs_shape_deviation": max(map(abs, shape)), "max_relative_power_depth_change": drift,
            "shallow_delta": other_shift, "shallow_g": other_g}


def compute():
    import camb

    cycles = json.loads(closure.OUTPUT.read_text())
    fits = json.loads(joint.OUTPUT.read_text())
    require(cycles["point"] == POINT and camb.__version__ == fits["camb"], "Incompatible fit inputs")
    point = json.loads((joint.ROOT / "vmf_comparison.json").read_text())["points"][POINT]
    rows = []
    for name in ("benchmark", "strong_screening"):
        par, = (p["mixed"]["parameters"] for p in fits["pairs"]
                if p["point"] == POINT and p["model"] == name and p["mnu_eV"] == MASS)
        backgrounds = [r for r in cycles["rows"] if r["model"] == name and r["mnu_eV"] == MASS]
        main, other = sorted(backgrounds, key=lambda r: r["release_start_ln_a"])
        power, checks = trajectory(point, main, cycles["phase_start"], par)
        result = spectrum(power, par["n_s"], par["A_gamma_1e9"] * 1e-9)
        # Change only the trial thermal history, without recalibrating the spectrum.
        control, second = trajectory(point, other, cycles["phase_start"], par)
        shift = result["kinetic_exponent_shift_delta"]
        ratio = control(0, shift, DEPTH) / result["chi_power_at_pivot"]
        ctrl_ns = tilt(control, shift)
        require(abs(ratio - 1) < 1e-4 and abs(ctrl_ns - par["n_s"]) < 1e-4, "Thermal profile dependence")
        rows.append({"model": name, "release_start_ln_a": main["release_start_ln_a"], **checks, **result,
                     "control": {"release_start_ln_a": other["release_start_ln_a"], **second,
                                 "power_over_main": ratio, "n_s": ctrl_ns}})
    return {"point": POINT, "mnu_eV": MASS, "camb": camb.__version__, "pivot_inv_Mpc": v7.K_PIVOT,
            "k_inv_Mpc": list(K), "vacuum_depth": DEPTH, "shallow_depth": SHALLOW, "deep_depth": DEEP, "rows": rows,
            "note": "Calibration to the mixed fits, not predictions of tilt or amplitude. Fixed Q, "
                    "zeta_gamma = g chi / 4. Sampled primordial shape only; no new fit or CMB transfer."}


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(compute(), indent=2, allow_nan=False) + "\n")
