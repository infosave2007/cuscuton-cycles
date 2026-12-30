#!/usr/bin/env python3
"""Fixed-parameter CLASS checks on both fitted E1_1 branches, not new chains.

Requires CLASS 3.4.5 with both patches in this directory. See README.md.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import cycle_closure as closure
    from . import mcmc_v9 as v9
else:
    import cycle_closure as closure
    import mcmc_v9 as v9

import numpy as np

from cuscuton_common import require

joint, v7, v8 = closure.joint, closure.v7, closure.v8
likelihood = v9.likelihood
OUTPUT = joint.OUTPUT.with_name("class_radiation.json")
MODES = ("ad", "bi", "cdi", "nid")
STAGES = ("ppf", "field", "split", "modulated", "running", "refined_split", "refined")


def initial_data(delta, ns, amplitude):
    """One coherent power spectrum. CLASS ad has eta=+1, hence zeta=-1."""
    ad, cdi, bi, nid, _ = joint.initial_vector(delta)
    result = {"A_s": amplitude * ad**2, "n_s": ns}
    if not delta:
        return result
    weights = dict(zip(MODES, (ad, bi, cdi, nid)))
    result["ic"] = ",".join(MODES)
    for mode in MODES[1:]:
        result["f_" + mode] = abs(weights[mode] / ad)
        result["n_" + mode] = ns
    for a, b in itertools.combinations(MODES, 2):
        result[f"c_{a}_{b}"] = math.copysign(1.0, weights[a] * weights[b])
    return result


def freeze_response(point, row, phase):
    """Response of the field before the trial entropy release, with Q fixed."""
    x0 = v8.today_x(row["H0_target"] / 100) * (closure.v4.E_B_BENCH_GEV / point["E_b_GeV"])**4
    ref = dict(params={k: row[k] for k in ("V_DE", "f_mat", "c_gam_r")}, phi=phase,
               x_s=row["x_s_over_x0"] * x0, rho_r0=point["charge_injected_each_bounce"])
    shape = closure.v4.make_periodic_hbb_potential(V_DE=row["V_DE"], c_de=row["c_de"])

    def field(d):
        model = v7.Background(ref, d, v7.MATTER_POWER * d)
        model.potential = shape
        start, _ = model.leave_bounce()
        early, _ = model.run(start, "density", lambda y, b: y[5] - 26, 1)
        later, _ = model.run(early, "density", lambda y, b: y[5] - 27, 1)
        return np.array([early[0], later[0]])

    require(row["N_today"] + row["release_start_ln_a"] > 27, "Plasma transition before field readout")
    values = [(field(d) - field(-d)) / (2 * d) for d in (0.01, 0.005)]
    slope = float(values[-1][-1])
    drift = float(np.max(np.abs(np.array(values) - slope)))
    require(drift < 1e-5, "Unstable frozen-field response")
    # d ln(c_r) = 4 zeta_gamma. Place all of the correlated perturbation
    # on the AD column whose signed coefficient is -(1-f_Q).
    ad = joint.initial_vector(point["delta_N_eff_total"])[0]
    return {"dphi_dlnc": slope, "max_derivative_change": drift, "u_per_ad": 4 * slope / ad}


def settings(par, delta):
    return {"h": par["H0"] / 100, "omega_b": par["omega_b_h2"], "omega_cdm": par["omega_c_h2"],
            "N_ncdm": 1, "m_ncdm": likelihood.M_NU, "T_ncdm": 0.71611, "Neff": joint.STANDARD + delta,
            "tau_reio": par["tau"], "gauge": "synchronous",
            **initial_data(delta, par["n_s"], 1e-9 * par["A_gamma_1e9"])}


def field_table(par, point, rows):
    h = par["H0"] / 100
    omega_m = (par["omega_b_h2"] + par["omega_c_h2"] + likelihood.M_NU / 93.14) / h**2
    s = math.exp(par["ln_x_s_over_x0"]) if "ln_x_s_over_x0" in par else 1e-3
    opts = joint.background_options(point, likelihood.M_NU)
    _, x, columns = v9.late_table(omega_m, h, abs(par.get("c_de", 1.3)), s, 1.0, rows,
                                  phi_freeze=opts["phi_freeze"], omega_r_h2=opts["omega_r_h2"])
    require(abs(x[-1] - 1) < 1e-6 and np.all(np.isfinite(columns)) and min(columns[:, 0]) > 0,
            "Invalid field table for paired PPF test")
    return columns


def local_running(model, par):
    """Quadratic approximation to the calibrated chi spectrum, not an extra fit."""
    pivot = json.loads(OUTPUT.with_name("pivot_closure.json").read_text())
    row, = (r for r in pivot["rows"] if r["model"] == model)
    require(row["n_s"] == par["n_s"] and math.isclose(row["A_gamma"], par["A_gamma_1e9"] * 1e-9),
            "Different pivot calibration")
    return row["running"]


def low_tt_diagnostic(power):
    """V7 cosmic-variance diagnostic, NOT added to the two V9 low-TT bins."""
    observed = np.array(v7.PLANCK_LOW_TT)
    ratio = observed / np.array(power)
    return float(0.86 * (2 * np.arange(2, 11) + 1) @ (ratio - 1 - np.log(ratio)))


def evaluate(job):
    from classy import Class

    model, stage, par, point, u = job
    delta = point["delta_N_eff_total"] if point else 0.0
    opts = settings(par, delta)
    opts.update({"output": "tCl,pCl,lCl,mPk", "lensing": "yes", "l_max_scalars": 2550,
                 "non_linear": "hmcode", "P_k_max_h/Mpc": 5.0})
    refined = stage in ("refined", "refined_split")
    if refined:
        opts.update(start_small_k_at_tau_c_over_tau_h=0.00075, start_large_k_at_tau_h_over_tau_k=0.035,
                    tol_perturbations_integration=5e-5, l_linstep=20, l_logstep=1.06)
        if point:
            opts.update(start_isocurvature_at_omega_tau=0.005)
    if stage == "running":
        alpha = local_running(model, par)
        opts.update(alpha_s=alpha, alpha_bi=alpha, alpha_cdi=alpha, alpha_nid=alpha)
    with TemporaryDirectory() as folder:
        if point:
            table = Path(folder) / "e1.dat"
            v9.write_table(table, field_table(par, point, 4001 if refined else 2001))
            opts.update({"Omega_Lambda": 0, "fluid_equation_of_state": "cuscuton", "cuscuton_file": str(table),
                         "use_ppf": "yes" if stage == "ppf" else "no",
                         "thermal_ncdm_nid": int(stage not in ("ppf", "field")),
                         "cuscuton_phi_ini": u if stage in ("modulated", "refined", "running") else 0.0})
        cosmo = Class()
        cosmo.set(opts)
        cosmo.compute()
        try:
            parts, low = v9.class_blocks(cosmo, par["tau"], par["cal"])
            chi = {k: float(v @ v) for k, v in parts.items()}
            require(abs(cosmo.Neff() - opts["Neff"]) < 1e-7, "CLASS neutrino normalization")
            result = {"chi2": sum(chi.values()), "parts": chi, "TT_2_to_10": low[2:11],
                      "low_TT_diagnostic": low_tt_diagnostic(low[2:11]),
                      "sigma8": float(cosmo.sigma8()), "r_drag_Mpc": float(cosmo.rs_drag()), "Neff": float(cosmo.Neff())}
        finally:
            cosmo.struct_cleanup()
            cosmo.empty()
    print(model, stage, result["chi2"], result["TT_2_to_10"][0], flush=True)
    return result


def inputs():
    fit = json.loads(joint.OUTPUT.read_text())
    cycles = json.loads(closure.OUTPUT.read_text())
    point = json.loads((joint.ROOT / "vmf_comparison.json").read_text())["points"]["E1_1"]
    jobs = [("lcdm", "control", fit["lcdm"]["parameters"], None, 0.0)]
    response = {}
    for pair in fit["pairs"]:
        if pair["point"] != "E1_1" or pair["mnu_eV"] != likelihood.M_NU:
            continue
        model, par = pair["model"], pair["mixed"]["parameters"]
        row = next(r for r in cycles["rows"] if r["model"] == model and r["mnu_eV"] == likelihood.M_NU
                   and r["release_start_ln_a"] == -35)
        require(row["H0_target"] == par["H0"], "Different cycle and fitted branch")
        response[model] = freeze_response(point, row, cycles["phase_start"])
        jobs.extend((model, stage, par, point, response[model]["u_per_ad"]) for stage in STAGES)
    jobs.append(("lcdm", "refined", fit["lcdm"]["parameters"], None, 0.0))
    return jobs, response


def verify_initial(par, delta, split):
    """Check curvatures at start and compare coherent transfers against CLASS P_m."""
    from classy import Class

    c = Class()
    c.set({**settings(par, delta), "output": "mTk,mPk", "k_output_values": "0.001", "P_k_max_1/Mpc": 0.2,
           "thermal_ncdm_nid": int(split), "start_small_k_at_tau_c_over_tau_h": 1e-5})
    c.compute()
    try:
        # CLASS exports in Newtonian gauge by default. Its time series starts
        # afresh for each column, in AD, BI, CDI, NID order.
        e = c.get_perturbations()["scalar"][0]
        first = np.r_[0, 1 + np.flatnonzero(np.diff(e["tau [Mpc]"]) < 0)]
        require(len(first) == 4, "Expected four initial conditions")
        w = np.array(joint.initial_vector(delta)[:4])
        fields = ("delta_g", "delta_b", "delta_cdm", "delta_ur", "delta_ncdm[0]")
        zeta = np.array([w @ (e[k][first] / n - e["phi"][first]) for k, n in zip(fields, (4, 3, 3, 4, 4))])
        n = joint.STANDARD + delta
        ur = n - (0.71611 / (4 / 11)**(1 / 3))**4
        expected = [1, 1, 1, 1 - delta / (ur if split else n), 1 if split else 1 - delta / n]
        require(max(abs(zeta - expected)) < 1e-6, f"Unexpected CLASS mode {zeta}")
        tf = c.get_transfer(0.0)
        k = tf[b"ad"]["k (h/Mpc)"] * c.h()
        dm = sum(x * tf[m.encode()]["d_m"] for x, m in zip(w, MODES))
        power = 2 * np.pi**2 / k**3 * par["A_gamma_1e9"] * 1e-9 * (k / 0.05)**(par["n_s"] - 1) * dm**2
        error = max(abs(value / c.pk_lin(kk, 0) - 1) for kk, value in zip(k, power) if 1e-4 < kk < 0.18)
        require(error < 1e-6, "Incoherent scalar power")
        return {"zeta": dict(zip(fields, zeta)), "max_relative_power_error": float(error)}
    finally:
        c.struct_cleanup()
        c.empty()


def compute(data, workers):
    import classy

    require(classy.__version__ == "v3.4.5", "Use patched CLASS 3.4.5")
    sha = hashlib.sha256(data.read_bytes()).hexdigest()
    require(sha == likelihood.SOURCES["planck2018_plik_lite_lensing_desi_dr2.npz"][1], "Unexpected likelihood data")
    likelihood.load_planck(data)
    likelihood.validate()
    jobs, response = inputs()
    checks = {name: verify_initial(jobs[1][2], jobs[1][3]["delta_N_eff_total"], flag)
              for name, flag in (("grouped", False), ("split", True))}
    with get_context("spawn").Pool(workers, initializer=likelihood.load_planck, initargs=(data,)) as pool:
        results = pool.map(evaluate, jobs, chunksize=1)
    models = {}
    for (model, stage, par, _, _), result in zip(jobs, results):
        branch = models.setdefault(model, {"parameters": par})
        branch[stage] = result
    for model in response:
        branch = models[model]
        for stage in STAGES[1:]:
            for key in ("desi_dr2", "priors"):
                require(abs(branch[stage]["parts"][key] - branch["ppf"]["parts"][key]) < 0.001,
                        "Perturbations changed the background or priors")
    return {"point": "E1_1", "method": "Fixed CAMB parameters, Planck + DESI, no refitting or chains",
            "class_version": classy.__version__, "sha256": sha, "delta_N_eff": jobs[1][3]["delta_N_eff_total"],
            "initial_checks": checks, "field_response": response, "models": models}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compute(args.data, args.jobs), indent=2, allow_nan=False) + "\n")
