#!/usr/bin/env python3
"""V9 likelihood for E1_1, weak screening, fixed production and correlated modes.

Run outside CI with the two CLASS patches. See the local README for the
conditional priors, data and diagnostics. No V8 or V9 benchmark is replaced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import class_radiation as cr
else:
    import class_radiation as cr

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from cuscuton_common import require

v9, fit = cr.v9, cr.likelihood
OUTPUT = cr.OUTPUT.with_name("e1_fit.json")
NAMES = ("theta100", "omega_b", "omega_c", "n_s", "A_gamma_exp", "tau", "calibration")
FIXED = (1.3, 1e-3, 1.0)
SEED = 17041
TRAIN = 168
# Same precision control as class_radiation.evaluate(..., "refined", ...).
REFINED = dict(start_small_k_at_tau_c_over_tau_h=0.00075, start_large_k_at_tau_h_over_tau_k=0.035,
               tol_perturbations_integration=5e-5, l_linstep=20, l_logstep=1.06)
# The acoustic angle in V9 is a smooth coordinate only. Use its original
# mapping and priors; the actual background and spectra are computed by CLASS.
MODEL = "strong_screening"  # existing V9 non-Lambda coordinate; c_de and s are fixed below
CASE = {}


def inputs():
    import classy

    require(classy.__version__ == "v3.4.5", "Need patched CLASS 3.4.5")
    record = json.loads(cr.OUTPUT.read_text())
    point = json.loads((cr.joint.ROOT / "vmf_comparison.json").read_text())["points"]["E1_1"]
    weak = record["models"]["benchmark"]
    require(record["delta_N_eff"] == point["delta_N_eff_total"], "Mismatched radiation inputs")
    return dict(point=point, u=record["field_response"]["benchmark"]["u_per_ad"],
                start=weak["parameters"], reference=weak["modulated"]["chi2"])


def centre(case):
    par = case["start"]
    p = np.array([*(par[k] for k in cr.joint.PARAMETERS[:7]), *FIXED])
    p[4] *= math.exp(-2 * p[5])
    p[0] = v9.acoustic_angle(p[0] / 100, p, MODEL)
    return p[:7]


def prepare(data, case):
    CASE.update(case)
    fit.load_planck(data / next(iter(fit.SOURCES)))
    fit.load_supernovae(data)


def parameters(q):
    p = np.r_[q, FIXED]
    h = v9.hubble_parameter(p, MODEL)
    return dict(H0=100 * h, omega_b_h2=p[1], omega_c_h2=p[2], n_s=p[3],
                A_gamma_1e9=p[4] * math.exp(2 * p[5]), tau=p[5], cal=p[6])


def exact(q, *, refined=False):
    """Return all nine whitened data blocks from ONE full CLASS integration."""
    from classy import Class

    par = parameters(q)
    point = CASE["point"]
    opts = cr.settings(par, point["delta_N_eff_total"])
    with TemporaryDirectory() as folder:
        table = Path(folder) / "weak.dat"
        v9.write_table(table, cr.field_table(par, point, 4001 if refined else 2001))
        if refined:
            opts.update(**REFINED, start_isocurvature_at_omega_tau=0.005)
        opts.update({"output": "tCl,pCl,lCl,mPk", "lensing": "yes", "l_max_scalars": 2550,
                     "non_linear": "hmcode", "P_k_max_h/Mpc": 5.0, "Omega_Lambda": 0,
                     "fluid_equation_of_state": "cuscuton", "cuscuton_file": str(table), "use_ppf": "no",
                     "thermal_ncdm_nid": 1, "cuscuton_phi_ini": CASE["u"]})
        cosmo = Class()
        cosmo.set(opts)
        cosmo.compute()
        try:
            parts, low = v9.class_blocks(cosmo, par["tau"], par["cal"], v9.SN_SETS)
            require(abs(cosmo.Neff() - opts["Neff"]) < 1e-7, "Neff drift")
            h = par["H0"] / 100
            omega = (q[1] + q[2] + fit.M_NU / 93.14) / h**2
            derived = [h, omega, float(cosmo.sigma8()), low[2]]
            vector = np.concatenate([parts[b] for b in v9.BLOCKS])
            require(np.isfinite(vector).all() and np.isfinite(derived).all(), "Nonfinite CLASS result")
            return vector, derived, np.array([len(parts[b]) for b in v9.BLOCKS])
        finally:
            cosmo.struct_cleanup()
            cosmo.empty()


def design(start):
    # Exact centre and symmetric axis probes, then a space-filling cloud.
    u = qmc.LatinHypercube(7, seed=SEED).random(TRAIN - 15)
    return start + v9.WIDTH * np.vstack([np.zeros(7), np.eye(7), -np.eye(7),
                                         1.45 * ndtri(0.01 + 0.98 * u)])


def cache_tag(data, case):
    import classy
    import scipy

    hashes = {k: hashlib.sha256((data / k).read_bytes()).hexdigest() for k in fit.SOURCES}
    require(hashes == {k: v[1] for k, v in fit.SOURCES.items()}, "Wrong V9 data bundle")
    # Cache only deterministic forward evaluations, not posterior draws.
    deps = [Path(__file__), Path(sys.modules[classy.Class.__module__].__file__)]
    deps += [Path(x.__file__) for x in (cr, cr.joint, v9, fit, cr.v8, v9.v4)]
    deps += list(Path(__file__).parent.glob("class_v9*.patch"))
    key = [case, hashes, FIXED, np.__version__, scipy.__version__,
           {x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in deps}]
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def evaluate(pool, path, points, tag):
    """Atomic checkpoints. Never discard failed likelihoods or mix parameter sets."""
    done = 0
    points = np.ascontiguousarray(points, dtype=float)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            done = len(saved["points"])
            require(str(saved["tag"]) == tag and np.array_equal(points[:done], saved["points"]),
                    f"Incompatible cache: {path}; use a clean work directory")
            vectors, derived, sizes = (saved[k] for k in ("vectors", "derived", "sizes"))
    if done < len(points):
        for i, (vec, aux, counts) in enumerate(pool.imap(exact, points[done:]), done):
            if not i:
                sizes = counts
                vectors = np.empty((len(points), len(vec)))
                derived = np.empty((len(points), len(aux)))
            elif i == done:
                vectors = np.vstack([vectors, np.empty((len(points) - done, len(vec)))])
                derived = np.vstack([derived, np.empty((len(points) - done, len(aux)))])
            require(np.array_equal(counts, sizes), "Likelihood block sizes changed")
            vectors[i], derived[i] = vec, aux
            n = i + 1
            if n == 1 or n % 12 == 0 or n == len(points):
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, tag=tag, points=points[:n], vectors=vectors[:n], derived=derived[:n], sizes=sizes)
                tmp.replace(path)
                print(path.stem, n, "/", len(points), flush=True)
    return vectors, derived, sizes


def train(data, work, workers):
    case = inputs()
    tag = cache_tag(data, case)
    work.mkdir(parents=True, exist_ok=True)
    points = design(centre(case))
    with get_context("spawn").Pool(workers, initializer=prepare, initargs=(data, case)) as pool:
        vectors, derived, sizes = evaluate(pool, work / "train.npz", points, tag)
    chi = v9.block_chi2(vectors[:1], sizes, "planck_desi")[0]
    require(abs(chi - case["reference"]) < 0.02, f"Fixed E1_1 not reproduced: {chi}")
    return points, vectors, derived, sizes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    train(args.data, args.work, args.jobs)
