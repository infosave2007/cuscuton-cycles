#!/usr/bin/env python3
"""Discrete radiation feedback on the weak E1_1 mixed-fit trajectory.

Each completed cycle supplies the next phase, surviving fluids and a fresh
176-mode production integral. Transfer that integral from scalar kinetic
energy at the next bounce. This is a return map, not a continuous quantum
stress tensor: the probe modes themselves see no simultaneous injection.
"""

from __future__ import annotations

import json
import math
from multiprocessing import get_context

if __package__:
    from . import pivot_closure as pivot
else:
    import pivot_closure as pivot

import vmf_comparison as bridge
from cuscuton_common import require

closure, joint = pivot.closure, pivot.joint
OUTPUT = pivot.OUTPUT.with_name("radiation_feedback.json")
MODEL, RELEASE, CYCLES = "benchmark", -35, 4


class IncomingGate:
    """Do not turn on reheating in RK stages overshooting the incoming H=0 event."""

    def background(self, y, branch, sign=1.0):
        b = super().background(y, branch, sign)
        if branch == "bounce" and sign < 0:
            b["Fr"] = b["Fm"] = 0.0
        return b


class WaveWindow(IncomingGate, pivot.WaveWindow):
    pass


class FeedbackCycle(IncomingGate, closure.ThermalCycle):
    def __init__(self, ref, bath, initial):
        super().__init__(ref, bath)
        self.initial = initial

    def bounce_background(self, phi, rho_r0=0.0):
        # Unlike the single-cycle initializer, retain bath and dust relics.
        return self.initial.copy()

    def run(self, y, branch, *args, **kwargs):
        # Resolve the energy constraint much more accurately than Q (~2e-9).
        kwargs["max_step"] = 0.005 if branch == "bounce" else 0.05
        return super().run(y, branch, *args, **kwargs)


def inject(before, charge):
    """Transfer only *new* quanta. Old charge is already part of before[2]."""
    kinetic = before[1]**2 / 2
    if not (0 <= charge < kinetic and before[1] > 0 and min(before[2:4]) >= 0):
        raise ValueError("Invalid incoming fluids or insufficient scalar kinetic energy")
    after = before.copy()
    after[0] %= pivot.v7.PERIOD
    after[1] = math.sqrt(2 * (kinetic - charge))
    after[2] += charge
    after[4:6] = 0.0  # H=0, restart the local e-fold clock; do not rescale densities
    error = float(after[1]**2 / 2 - kinetic + charge)
    require(abs(error) < 1e-14, "Bounce transfer did not conserve energy")
    return after, error


def reheat(base, initial, q, thermal_reference):
    """Recover the hot charge before the entropy-release window; update today's clock."""
    ref = dict(base.ref, phi=float(initial[0]), rho_r0=q)
    model = FeedbackCycle(ref, base.bath, initial)
    y, _ = model.leave_bounce()
    y, _ = model.run(y, "density", lambda s, _b: s[5] - 20, 1)
    b = model.background(y, "density")
    require(max(b["Fr"] * b["v"] / b["rr"], b["Fm"] * b["v"] / b["rm"]) < 1e-12 * b["H"],
            "Readout before reheating ended")
    thermal = math.exp(y[2] + 4 * y[5]) - q
    dust = math.exp(y[3] + 3 * y[5])
    ref["N_today"] += math.log(thermal / thermal_reference) / 4
    require(20 < ref["N_today"] + model.bath.start, "Readout after entropy release")
    return model, thermal, dust


def remnants(model, end, thermal, dust):
    """Independent dilution checks. In the far tail a^4 rho_bath = A + B a."""
    bath, N = model.bath, float(end[5])
    n = N - model.ref["N_today"]
    require(n > 4, "Expected the late massive-neutrino tail")
    gain = math.exp(bath.log_gain + bath.mass(4)) / bath.rel * (1 - bath.tail + bath.tail * math.exp(n - 4))
    old_q = model.ref["rho_r0"] * math.exp(-4 * N)
    bath_error = float((end[2] - old_q) / (thermal * gain * math.exp(-4 * N)) - 1)
    dust_error = float(end[3] / (dust * math.exp(-3 * N)) - 1)
    require(abs(bath_error) < 1e-5 and abs(dust_error) < 1e-7, "Surviving fluids do not match dilution")
    return old_q, bath_error, dust_error


def inputs():
    import camb

    fits = json.loads(joint.OUTPUT.read_text())
    cycles = json.loads(closure.OUTPUT.read_text())
    calibration = json.loads(pivot.OUTPUT.read_text())
    require(camb.__version__ == fits["camb"] == calibration["camb"] and
            pivot.POINT == cycles["point"] == calibration["point"] and pivot.MASS == calibration["mnu_eV"],
            "Incompatible feedback inputs")
    point = json.loads(bridge.OUTPUT.read_text())["points"][pivot.POINT]
    par, = (p["mixed"]["parameters"] for p in fits["pairs"]
            if p["point"] == pivot.POINT and p["model"] == MODEL and p["mnu_eV"] == pivot.MASS)
    row, = (r for r in cycles["rows"] if r["model"] == MODEL and r["mnu_eV"] == pivot.MASS
            and r["release_start_ln_a"] == RELEASE)
    spectrum, = (r for r in calibration["rows"] if r["model"] == MODEL and r["release_start_ln_a"] == RELEASE)
    base, _, _ = pivot.fitted_cycle(point, row, cycles["phase_start"], par)
    return base, point, spectrum["kinetic_exponent_shift_delta"]


def sequence(seed_factor, *, setup=None, cycles=CYCLES):
    """Iterate a fixed (background, radiation point, kinetic shift) without refitting."""
    base, point, shift = inputs() if setup is None else setup
    grav, chi, _ = bridge.inputs()
    before = base.bounce_background(base.ref["phi"])
    q = seed_factor * base.ref["rho_r0"]
    initial, _ = inject(before, q)
    model, thermal, dust = reheat(base, initial, q, point["thermal_charge"])
    rows = []
    for i in range(1, cycles + 1):
        trace, end = model.full()
        N = float(end[5])
        residual = float(model.background(end, "bounce", -1)["rho"] - (1 + 2 * model.x_s))
        require(abs(residual) < 1e-12, "Incoming bounce density drift")
        old_q, bath_error, dust_error = remnants(model, end, thermal, dust)
        window = WaveWindow(model, N)
        settings = {"kinetic_exponent_shift_delta": shift, "thermal_charge": thermal}
        production = bridge.integrate_wave_trace(grav, chi, settings, window, trace, end)
        parts = production["components"]
        produced = sum(item["charge"] for item in parts.values())
        new_q = old_q + produced
        after, error = inject(end, produced)
        following, next_thermal, next_dust = reheat(base, after, new_q, point["thermal_charge"])
        require(abs(following.background(after, "bounce")["rho"] - (1 + 2 * model.x_s)) < 1e-12,
                "Outgoing bounce density drift")
        rows.append({"cycle": i, "phase": model.ref["phi"], "next_phase": following.ref["phi"],
                     "dN_total": N, "N_today": model.ref["N_today"], "Q": q, "thermal_charge": thermal,
                     "delta_N_eff": pivot.v8.DNEFF_PER_RATIO * q / thermal, "components": parts,
                     "Q_produced": produced, "Q_diluted": old_q, "Q_next": new_q,
                     "next_thermal_charge": next_thermal, "next_delta_N_eff": pivot.v8.DNEFF_PER_RATIO * new_q / next_thermal,
                     "relative_Q_step": new_q / q - 1, "rho_bath_end": float(end[2] - old_q),
                     "rho_dust_end": float(end[3]), "bath_dilution_error": bath_error, "dust_dilution_error": dust_error,
                     "kinetic_before": float(end[1]**2 / 2), "kinetic_after": float(after[1]**2 / 2),
                     "transfer_error": error, "bounce_density_error": residual, "max_wave_N": window.max_N})
        print(f"seed {seed_factor:g}, cycle {i}: Q_next={new_q:.12g}, step={new_q/q-1:+.3g}", flush=True)
        q, model, thermal, dust = new_q, following, next_thermal, next_dust
    return {"seed_factor": seed_factor, "cycles": rows}


def compute():
    base, point, shift = inputs()
    with get_context("spawn").Pool(2) as pool:
        runs = pool.map(sequence, (1.0, 2.0))
    return {"point": pivot.POINT, "model": MODEL, "mnu_eV": pivot.MASS, "release_start_ln_a": RELEASE,
            "params": base.ref["params"], "c_de": base.ref["c_de"], "x_s": base.ref["x_s"],
            "E_b_GeV": point["E_b_GeV"], "kinetic_exponent_shift_delta": shift,
            "Q_reference": base.ref["rho_r0"], "runs": runs,
            "note": "Finite discrete feedback at bounces. Same potential and trial bath in all cycles; "
                    "surviving bath energy joins the new plasma. No continuous backreaction or new fit."}


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(compute(), indent=2, allow_nan=False) + "\n")
