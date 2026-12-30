#!/usr/bin/env python3
"""Finite-band, continuous test-field backreaction across a weak E1_1 bounce.

This is a separate closure, NOT the renormalized second-order stress of
the constrained cuscuton + metric system. It does not smooth a prescribed
radiation charge. The wave stress and field exchange are evaluated on the
evolving background at every Runge-Kutta stage.
"""
from __future__ import annotations

import json
import math

import numpy as np
from scipy.integrate import solve_ivp

if __package__:
    from . import e1_modes as modes
else:
    import e1_modes as modes

from cuscuton_common import require, smooth_hubble_gate

feedback, pivot = modes.feedback, modes.pivot
LEFT, RIGHT = modes.LEFT, 8.
OUTPUT = modes.OUTPUT.with_name("e1_continuous.json")


class Band:
    """U=a exp(b) sqrt(2k) h, P=a² exp(b) sqrt(2/k) dh/dt per complex mode."""

    def __init__(self, data, hbar, *, mass_subtraction=True):
        rows = data["modes"]
        if not rows or not 0 < hbar < math.inf:
            raise ValueError("Need a nonempty mode grid and a positive finite energy scale")
        self.delta = data["delta"]
        self.subtract = float(mass_subtraction)
        self.k = np.array([r["k"] for r in rows])
        self.L = float(np.median([r["N"] for r in rows]))
        self.v_in = float(np.median([r["v"] for r in rows]))
        self.weights = np.empty(len(rows))
        self.parts = {}
        i = 0
        for key in modes.CHANNELS:
            n = sum(r["channel"] == key for r in rows)
            s = self.parts[key] = slice(i, i+n)
            require(n > 1 and all(r["channel"] == key for r in rows[s]), "Bad mode ordering")
            logk = np.log(self.k[s])
            require(np.isfinite(logk).all() and np.all(np.diff(logk) > 0), "Bad k grid")
            widths = np.diff(np.r_[logk[0], (logk[1:] + logk[:-1])/2, logk[-1]])
            self.weights[s] = hbar * (2 if key == "gravitons" else 1) * widths * self.k[s]**4 / (2*math.pi**2)
            i += n
        require(i == len(rows) and data["phi_match"] == LEFT, "Different incident section")
        self.phi, self.chi = self.parts["phi"], self.parts["chi"]
        initial = np.array([r["mode"] for r in rows]).T
        norm = wronskian(initial)
        require(np.max(abs(norm-1)) < 1e-4, "Lost incident normalization")
        self.initial = initial / np.sqrt(norm)

    def stress(self, x, a, wave):
        """Return a^4 times (rho, pressure, scalar exchange per unit phi).

        Subtract the free zero point and, optionally, the local term linear
        in V''. The same subtraction is used in rho, p and the scalar source.
        This finite-band prescription is not fourth-order adiabatic subtraction.
        """
        u, z, p, q = wave
        U = u*u + z*z
        P = p*p + q*q
        s, c = self.phi, self.chi
        m2, dm = modes.mass(x)
        bp = modes.v7.kinetic_factor(x, self.delta)[1]
        d = (a/self.k[s])**2
        kinetic, gradient = P - 1, U - 1
        energy = kinetic + gradient
        pressure = kinetic - gradient/3
        energy[s] += m2*d*(U[s] - self.subtract)
        pressure[s] -= m2*d*(U[s] - self.subtract/3)
        exchange = dm * (self.weights[s] @ (d*(U[s] - self.subtract)))
        exchange += 2*bp * (self.weights[c] @ (U[c] - P[c]))
        return self.weights*energy/4, self.weights*pressure/4, exchange/4

    def rates(self, x, a, H, v, wave):
        u, z, p, q = wave
        w = self.k/a
        B = np.full_like(w, H)
        B[self.chi] += modes.v7.kinetic_factor(x, self.delta)[1]*v
        r = w.copy()
        r[self.phi] += modes.mass(x)[0]/w[self.phi]
        return np.array([B*u+w*p, B*z+w*q, -B*p-r*u, -B*q-r*z])


def wronskian(wave):
    u, z, p, q = wave
    return z*p-u*q


def ramp(x, start, stop):
    """C² switch and its derivative with respect to the field."""
    if x <= start:
        return 0., 0.
    if x >= stop:
        return 1., 0.
    t = (x-start)/(stop-start)
    return t**3*(10-15*t+6*t*t), 30*t*t*(1-t)**2/(stop-start)


def bounce(base, band, incoming, *, right=RIGHT, onset=-0.78, coupling=1., tol=2e-11, sample=False):
    """Advance from the last contraction through H=0 to the radiation handoff.

    Independent variable x = unwrapped phi - period, with v > 0. Densities
    here are many orders above x_s, so screening is exponentially small.
    """
    v0, H0, bath, dust = incoming
    require(0 < v0 and H0 < 0 and min(bath, dust) >= 0 and 0 <= coupling <= 1, "Bad matching state")
    require(LEFT < onset < 0 and 4 < right <= 11, "Invalid matching windows")
    # y[5:8] are integrated scalar work, geometry work and entry work;
    # y[8:11] are the three already free-streaming comoving charges.
    initial = np.r_[v0, H0, band.L, bath, dust, np.zeros(6), band.initial.ravel()]

    def active(x, y):
        e, p, J = band.stress(x, math.exp(y[2]), y[11:].reshape(4, -1))
        entry, de = ramp(x, LEFT, onset)
        exit_, dx = ramp(x, right-2, right)
        live = entry - exit_
        free = y[8:11].sum()
        energy = e.sum()
        return live*energy + free, live*p.sum()+free/3, live*J, de*energy, dx, e

    def rhs(x, y):
        v, H, N, rr, rm = y[:5]
        a = math.exp(N)
        wave = y[11:].reshape(4, -1)
        E, P, J, entry, dx, e = active(x, y)
        V, slope = base.potential(x)
        rho = v*v/2 + V + rr + rm + coupling*E/a**4
        total = v*v + 4*rr/3 + rm + coupling*(E+P)/a**4
        fr = base.c_r * v**3 * smooth_hubble_gate(H, modes.v7.v6.H_SW)
        fm = fr * base.f_mat
        out = np.empty_like(y)
        out[:8] = (-3*H*v - slope - fr - fm - coupling*(J+entry)/a**4, -0.5*total*(1-2*rho),
                   H, -4*H*rr + fr*v, -3*H*rm + fm*v, v*J, H*(E-3*P), v*entry)
        # The disappearing fraction joins the fluid at equal energy, with
        # no second debit to the scalar. Pressure approaches radiation smoothly.
        out[8:11] = [v*dx*e[s].sum() for s in band.parts.values()] if dx else 0.
        out[11:] = band.rates(x, a, H, v, wave).ravel()
        return out/v

    def zero(x, y):
        return y[1]

    solution = solve_ivp(rhs, (LEFT, right), initial, method="DOP853", rtol=tol, max_step=0.01,
                         atol=np.r_[[1e-14]*3, 1e-25, 1e-49, np.full(6, 1e-21),
                                    np.full(band.initial.size, tol*0.01)], events=zero)
    require(solution.success and len(solution.t_events[0]) == 1 and solution.y[0].min() > 0,
            "Did not get one monotonic-field bounce")
    phase = float(solution.t_events[0][0])
    yb = solution.y_events[0][0]
    Nb = float(yb[2])
    y = solution.y[:, -1]
    a = math.exp(y[2])
    wave = y[11:].reshape(4, -1)
    e = y[8:11]
    factor = math.exp(-4*Nb)
    Q = float(e.sum()*factor)
    pieces = dict(zip(modes.CHANNELS, (e*factor).tolist()))
    residual = float((e.sum()-sum(y[5:8]))*factor/Q)
    norm = abs(wronskian(wave)-1)
    be, bp, *_ = active(phase, yb)
    errors, ratios, history = [], [], []
    for x, r in zip(solution.t, solution.y.T):
        E, P, J, entry, *_ = active(x, r)
        re = E*math.exp(-4*r[2])
        rho = r[0]**2/2 + base.potential(x)[0] + r[3] + r[4] + coupling*re
        errors.append(abs(3*r[1]**2 - rho*(1-rho)))
        ratios.append(abs(re)/rho)
        if sample and (not history or x-history[-1]["phi"] >= 0.05 or x == right):
            history.append(dict(phi=float(x), H=float(r[1]), N=float(r[2]-Nb), Q=float(E*factor),
                                pressure_a4=float(P*factor), dQ_scalar_dphi=float((J+entry)*factor)))
    info = dict(phase=phase, N_offset=Nb, Q=Q, components=pieces, entry_Q=float(y[7]*factor),
                scalar_exchange=float(y[5]*factor), geometry_work=float(y[6]*factor),
                bounce_rho_wave=float(be*factor), bounce_p_wave=float(bp*factor),
                max_abs_wave_fraction=float(max(ratios)), max_constraint=float(max(errors)),
                relative_balance=residual, max_norm_error=float(norm.max()),
                scaled_norm_error=float(np.max(norm/(1+np.sum(wave**2, axis=0)))))
    if sample:
        info["history"] = history
    # After the matching section the effective description is free radiation.
    final = np.array([right, y[0], y[3] + coupling*e.sum()/a**4, y[4], y[1], y[2]-Nb])
    return info, final


def approach(model, start):
    """Physical incoming state on the matching plane; no projection onto a fixed phase."""
    y, _ = model.run(start, "density", lambda _s, b: 1. if b["V"] >= 0 else b["rho"] + 0.1*b["V"], -1)
    y[4] = H_in = model.background(y, "density")["H"]
    y, _ = model.run(y, "hubble", lambda s, _: s[4]/H_in + 1, -1, H_in=H_in)
    y, _ = model.run(y, "density", lambda s, _: s[0] - modes.v7.PERIOD - LEFT, 1, -1.)
    b = model.background(y, "density", -1.)
    return np.array([b["v"], b["H"], b["rr"], b["rm"]]), float(y[5])


def first(base):
    start, _ = base.leave_bounce()
    return approach(base, start)[0]


def propagate(base, point, record, y, Q):
    """Carry the actual post-transfer state to the next contraction."""
    ref = dict(base.ref, rho_r0=Q)
    model = feedback.FeedbackCycle(ref, base.bath, y)
    z = y.copy()
    z[2:4] = np.log(z[2:4])
    hot, _ = model.run(z, "density", lambda s, _: s[5] - 20, 1)
    thermal = float(math.exp(hot[2]+4*hot[5])-Q)
    dust = math.exp(hot[3]+3*hot[5])
    ref["N_today"] += math.log(thermal/point["thermal_charge"])/4
    require(0 < y[5] < 20 < ref["N_today"]+base.bath.start, "Wrong thermal matching surfaces")
    today, _ = model.run(hot, "density", lambda s, _: s[5]-ref["N_today"], 1)
    b = model.background(today, "density")
    unit = modes.v8.today_x(1.)*(pivot.v4.E_B_BENCH_GEV/point["E_b_GeV"])**4
    par = record["parameters"]
    incoming, N = approach(model, today)
    end = np.array([0., incoming[0], incoming[2], incoming[3], incoming[1], N])
    old_q, bath_err, dust_err = feedback.remnants(model, end, thermal, dust)
    observables = dict(thermal=thermal, delta_N_eff=modes.v8.DNEFF_PER_RATIO*Q/thermal,
                       relative_H0_error=float(math.sqrt(3/unit)*b["H"]*100/par["H0"] - 1),
                       relative_omega_cb_error=float(b["rm"]/unit/(par["omega_b_h2"]+par["omega_c_h2"])-1),
                       rel_bath_error=bath_err, rel_dust_error=dust_err)
    return incoming, N, old_q, observables


def sequence(base, point, record, band, cycles, *, save_exit=False):
    """Count full bounce-to-bounce intervals, including the final crossing."""
    incoming = first(base)
    N = 0.
    prior_Q = 0.  # the initial tiny radiation relic is included in the bath
    rows = []
    require(band.delta == record["delta"], "Different incident wave tilt")
    for i in range(cycles+1):
        info, outgoing = bounce(base, band, incoming, sample=i == 0)
        dN = N - band.L + info["N_offset"]
        if rows:
            rows[-1]["dN"] = dN
        info.update(bounce=i, incident_v_shift=float(incoming[0]/band.v_in-1),
                    carried_Q=prior_Q*math.exp(4*(band.L-info["N_offset"])))
        require(abs(info["incident_v_shift"]) < 1e-6, "Recompute the incident waves")
        require(abs(info["relative_balance"]) < 1e-5 and info["max_constraint"] < 1e-11,
                "Unresolved energy transfer")
        rows.append(info)
        if i < cycles:
            incoming, N, prior_Q, obs = propagate(base, point, record, outgoing, info["Q"]+info["carried_Q"])
            info.update(obs)
        if i % 5 == 0 or i == cycles:
            print("bounce", i, "Q", info["Q"], "phase", info["phase"], flush=True)
    if save_exit:
        rows[-1]["outgoing"] = outgoing.tolist()
    return rows


def test_field_reference():
    """Original V8 single-wave test-field solver, not used to set the outgoing Q."""
    from scipy.integrate import trapezoid

    modes.prepare()
    window = feedback.WaveWindow(modes.MODEL, modes.END[5])
    k = np.array(modes.grid()["phi"])
    n = [modes.v8.phi_number(float(ki), window, modes.TRACE, modes.END, "test_field") for ki in k]
    return float(trapezoid(modes.v7.quanta_energy(np.log10(k), n, hbar=window.hbar), np.log(k)))


def controls(base, point, record, work):
    """Vary the numerical accuracy, incoming band and assumptions one at a time."""
    data = json.loads(modes.OUTPUT.read_text())
    incoming = first(base)
    cases = {"passive": dict(coupling=0.), "tighter": dict(tol=2e-12),
             "earlier_handoff": dict(right=7.), "later_handoff": dict(right=9.),
             "short_entry": dict(onset=-0.89), "long_entry": dict(onset=-0.60),
             "zero_point_only": {}, "extended": {}, "fine": {}, "deep": {}}
    precision = {"passive_tighter": dict(coupling=0., tol=2e-12), "tightest": dict(tol=2e-13),
                 "passive_tightest": dict(coupling=0., tol=2e-13), "late_tail": dict(right=10.)}
    cases.update(precision)
    rows = {}
    for key, kw in cases.items():
        source = json.loads((work / (key+".json")).read_text()) if key in ("deep", "fine", "extended") else data
        band = Band(source, base.hbar, mass_subtraction=key != "zero_point_only")
        require(band.delta == record["delta"], "Mismatched kinetic exponent")
        info, out = bounce(base, band, incoming, **kw)
        info.update(options=kw, modes=len(band.k))
        if not key.startswith("passive"):
            info.update(propagate(base, point, record, out, info["Q"])[3])
        rows[key] = info
        print(key, info["Q"], info["max_abs_wave_fraction"], info["relative_balance"], flush=True)
    return rows


def report(base, point, record, rows, checks, phi_reference):
    import hashlib

    parts = record["cycles"][0]["components"]
    asymptotic = {key: r["charge"] for key, r in parts.items()}
    asymptotic["phi"] = phi_reference
    source = modes.OUTPUT
    return {"point": record["point"], "scale": record["initial_background"]["x_s_over_x0"],
            "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "E_b_GeV": point["E_b_GeV"], "c_gam_r": base.c_r,
            "entry_window": [LEFT, -0.78], "handoff_window": [RIGHT-2, RIGHT], "delta": record["delta"],
            "independent_passive_asymptotic": asymptotic, "discrete_pair_Q": record["cycles"][0]["Q_next"],
            "intervals": len(rows)-1, "bounces": rows, "controls": checks,
            "scope": "Coupled finite-band test-field stress in the bounce window; common incident state, "
                     "fluid outside. Not a renormalized quantum stress tensor of the constrained system."}


def main():
    import argparse
    from tempfile import TemporaryDirectory
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    base, point, record = modes.setup()
    data = json.loads(modes.OUTPUT.read_text())
    band = Band(data, base.hbar)
    require(band.delta == record["delta"] and len(band.k) == 176, "Wrong incident waves")
    rows = sequence(base, point, record, band, 50)
    with TemporaryDirectory() as folder:
        work = Path(folder)
        for key, mesh, depth in (("deep", "base", 2.), ("fine", "fine", 1.), ("extended", "extended", 1.)):
            data = modes.compute(args.jobs, depth_factor=depth, mesh=mesh)
            (work / (key+".json")).write_text(json.dumps(data, allow_nan=False))
        checks = controls(base, point, record, work)
    result = report(base, point, record, rows, checks, test_field_reference())
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
