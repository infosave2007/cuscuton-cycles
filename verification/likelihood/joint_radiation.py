#!/usr/bin/env python3
"""Conditional Planck + DESI test of the V7 split. Not a CLASS chain or a full cycle fit.

python verification/likelihood/joint_radiation.py --data /path/to/planck2018_plik_lite_lensing_desi_dr2.npz --jobs 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from multiprocessing import get_context
from pathlib import Path

if __package__:
    from . import fit_v8 as fit
else:
    import fit_v8 as fit

import numpy as np

import thermal_matching
from cuscuton_common import require

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "joint_radiation.json"
STANDARD = fit.v8.N_EFF_STANDARD
C = thermal_matching.NEUTRINO_TO_PHOTON
PARAMETERS = ("H0", "omega_b_h2", "omega_c_h2", "n_s", "A_gamma_1e9", "tau", "cal", "c_de", "ln_x_s_over_x0")
# Rounded starting guesses matching V8's strong H(z) shape over -2.4 < ln a < 0.
# The original c_de, s can give a sign change in rho_DE for the new frozen fields.
STRONG_SEEDS = {"V8_candidate": (1.78, 0.79), "E1_1": (1.94, 0.80), "E1_2": (1.96, 0.80)}


def initial_vector(delta: float) -> list[float]:
    """CAMB (AD, CDM, baryon, NID, NIV), normalized to zeta_gamma=1.

    At k eta -> 0, eta_s=v1, delta_gamma=-r*v4, delta_fs=v4 and
    delta_c,b=v2,3. Model the unmodulated charge as free-streaming radiation,
    grouped with neutrinos. The grouping is approximate for massive neutrinos.
    """
    if not math.isfinite(delta) or delta < 0:
        raise ValueError("Invalid extra radiation")
    n = STANDARD + delta
    f = C * delta / (1 + C * n)
    return [-(1 - f), 3 * f, 3 * f, -4 * delta / (n * (1 + C * n)), 0.0]


def check_initial(P, delta, mnu):
    """Read back the curvatures from CAMB, including the synchronous metric sign."""
    import camb

    names = ["etak", "delta_photon", "delta_baryon", "delta_cdm", "delta_neutrino"]
    if mnu:
        names.append("delta_nu")
    k = 0.001
    row = camb.get_background(P).get_time_evolution(k, np.array([0.1, 0.3]), names)[0]
    zeta = -row[0] / k + row[1:] / np.array([4, 3, 3, 4, 4][:len(row) - 1])
    expected = [1, 1, 1] + [STANDARD / (STANDARD + delta)] * (len(zeta) - 3)
    error = float(np.max(np.abs(zeta - expected)))
    require(error < 1e-7, f"Unexpected CAMB initial mode: {zeta}")
    return error


def start(model):
    records = json.loads((ROOT / "data/v8_likelihood_fits.json").read_text())["fits"]
    seed = next(d for d in records if d["data"] == "planck_desi" and d["model"] == model and d.get("delta0", 1) == 1)
    p = [100 * seed["h"], seed["omega_b_h2"], seed["omega_c_h2"], seed["n_s"], seed["A_s_1e9"], seed["tau"], 1.0]
    if model == "strong_screening":
        p.extend((seed["c_de"], math.log(seed["x_s_over_x0"])))
    return np.array(p), np.array([*fit.STEP, *fit.STARTS[model][1]])


def background_options(point, mnu):
    delta = point["delta_N_eff_total"]
    return dict(mnu=mnu, phi_freeze=point["phi_freeze"],
                omega_r_h2=fit.v8.OMEGA_R_H2 * (1 + C * delta / (1 + C * STANDARD)))


def min_density(late):
    minimum = float(np.min(late["rho_de"][late["N"] > -3]))
    require(math.isfinite(minimum), "Nonfinite PPF background")
    return minimum


def local_fit(evaluate, p, scale, rounds):
    """Finite-difference Gauss-Newton estimates, not likelihood extrema.

    Each branch gets its own Jacobian. Keep only steps lowering the actual
    chi-square; repeat the linearization at the interior point.
    """
    def checked(x):
        result = evaluate(x)
        require(result is not None, "PPF seed or derivative crosses zero density; change the starting point")
        return result

    residual, seed = checked(p)
    best = seed
    history = []
    for _ in range(rounds):
        jac = np.column_stack([(checked(p + step)[0] - checked(p - step)[0]) / 0.3
                               for step in np.diag(0.15 * scale)])
        for _step in range(5):
            shift, _, rank, _ = np.linalg.lstsq(jac, -residual, rcond=None)
            require(rank == len(p), "Degenerate local fit")
            if np.linalg.norm(jac @ shift) < 0.005:
                break
            for fraction in (1, 0.5, 0.25):
                trial = p + fraction * scale * shift
                evaluated = evaluate(trial)
                if evaluated is None:
                    continue
                vector, result = evaluated
                if result["chi2"] < best["chi2"]:
                    p, residual, best = trial, vector, result
                    break
            else:
                break
        history.append(best["chi2"])
    return {"seed_chi2": seed["chi2"], "seed_bao_chi2": seed["chi2_parts"]["desi_dr2"],
            "after_linearizations": history, "parameters": dict(zip(PARAMETERS, p)), **best}


def run(job):
    import camb

    name, model, mnu, mixed, point = job
    delta = point["delta_N_eff_total"]
    initial_error = None
    p0, scale = start(model)
    if model == "strong_screening":
        p0[7:] = STRONG_SEEDS[name]

    def evaluate(p):
        nonlocal initial_error
        # V8 late PPF table only; CAMB computes its own thermal background.
        de, minimum = None, None
        if model != "lcdm":
            late = fit.late_solution(model, p, 1, **background_options(point, mnu))
            minimum = min_density(late)
            if minimum <= 0:
                return None  # no regular PPF representation across rho_DE=0
            de = fit.ppf_table(late)
        P = fit.camb_params(p, de, mnu=mnu, nnu=STANDARD + delta)
        if mixed:
            P.scalar_initial_condition = "initial_vector"
            P.InitialConditionVector = initial_vector(delta)
        if initial_error is None:
            initial_error = check_initial(P, delta if mixed else 0.0, mnu)
        parts, derived = fit.residual_parts(p, "planck_desi", camb.get_results(P))
        chi = {k: float(v @ v) for k, v in parts.items()}
        result = {"chi2": sum(chi.values()), "chi2_parts": chi, "min_rho_de": minimum,
                  "r_drag_Mpc": float(derived["rdrag"]), "z_eq": float(derived["zeq"])}
        return np.concatenate(list(parts.values())), result

    result = local_fit(evaluate, p0, scale, 2 if name == "E1_1" else 1)
    result["max_initial_zeta_error"] = initial_error
    print(name, model, mnu, mixed, result["after_linearizations"], flush=True)
    return result


def inputs(point):
    split = point["split"]
    require(abs(split["zeta_Q"]) < 1e-7 and abs(split["S_m_thermal"]) < 1e-6,
            "V7 does not justify the assumed initial mode")
    thermal = thermal_matching.compare(point)
    vector = initial_vector(point["delta_N_eff_total"])
    require(abs(thermal["quanta_fraction_early"] - split["quanta_fraction"]) < 1e-9 and
            abs(thermal["quanta_fraction_late"] - vector[1] / 3) < 1e-12, "Charge transfer mismatch")
    old, _ = start("strong_screening")
    transferred = fit.late_solution("strong_screening", old, 1, **background_options(point, fit.M_NU))
    return {"phi_freeze": point["phi_freeze"], "delta_N_eff_total": point["delta_N_eff_total"],
            "min_rho_de_at_old_strong_seed": min_density(transferred),
            "initial_vector": vector, "matching": thermal}


def compute(data, jobs):
    import camb

    require(camb.__version__ == "1.6.0", "Use CAMB 1.6.0")
    sha = hashlib.sha256(data.read_bytes()).hexdigest()
    require(sha == fit.SOURCES["planck2018_plik_lite_lensing_desi_dr2.npz"][1], "Unexpected data SHA-256")
    fit.load_planck(data)
    validation = fit.validate()
    points = {k: inputs(p) for k, p in json.loads((ROOT / "vmf_comparison.json").read_text())["points"].items()}
    tasks = [("control", "lcdm", fit.M_NU, False, {"delta_N_eff_total": 0.0})]
    for key, point in points.items():
        for model in ("benchmark", "strong_screening"):
            masses = [fit.M_NU, 0.0] if key == "E1_1" and model == "benchmark" else [fit.M_NU]
            for mass in masses:
                tasks.extend((key, model, mass, mode, point) for mode in (False, True))
    with get_context("spawn").Pool(jobs, initializer=fit.load_planck, initargs=(data,)) as pool:
        results = pool.map(run, tasks, chunksize=1)
    pairs = []
    for i in range(1, len(tasks), 2):
        name, model, mass, _, point = tasks[i]
        ad, mixed = results[i:i + 2]
        require(abs(ad["seed_bao_chi2"] - mixed["seed_bao_chi2"]) < 1e-7, "Initial mode changed the BAO background")
        pairs.append({"point": name, "model": model, "mnu_eV": mass,
                      "delta_chi2_fixed_seed": mixed["seed_chi2"] - ad["seed_chi2"],
                      "delta_chi2_local": mixed["chi2"] - ad["chi2"], "adiabatic": ad, "mixed": mixed})
    return {"method": "Conditional V8 PPF, Planck 2018 + DESI DR2; local estimates, not V9 chains",
            "camb": camb.__version__, "sha256": sha, "plik_lite_test_loglike": validation["plik_lite_test_loglike"],
            "points": points, "lcdm": results[0], "pairs": pairs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    record = compute(args.data, args.jobs)
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
