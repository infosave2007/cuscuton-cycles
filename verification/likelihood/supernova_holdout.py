#!/usr/bin/env python3
"""Score the fixed joint_radiation Planck + DESI geometries on each SN sample.

These samples were not in that fit, but were used in V8. Not a blind test.
Use fit_v8.py --data DIR --download first, then run this script with --data DIR.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from . import joint_radiation as joint
else:
    import joint_radiation as joint

import numpy as np

from cuscuton_common import require

fit = joint.fit
OUTPUT = joint.OUTPUT.with_name("supernova_holdout.json")
POINT = "E1_1"
SAMPLES = ("pantheonplus", "union3", "desy5", "dovekie")


def fixed_fits(record):
    rows = {"lcdm": record["lcdm"]}
    for model in ("benchmark", "strong_screening"):
        selected = [p["mixed"] for p in record["pairs"] if p["point"] == POINT
                    and p["model"] == model and p["mnu_eV"] == fit.M_NU]
        require(len(selected) == 1, f"Expected one {model} fit at {POINT}")
        rows[model] = selected[0]
    for row in rows.values():
        require(set(row["chi2_parts"]) == {"plik_lite", "low_TT", "lensing", "desi_dr2", "priors"},
                "Expected a Planck + DESI fit without supernovae")
    return rows


def geometry(model, row, point):
    """Rebuild the fitted background only: initial perturbations do not enter distances."""
    import camb

    keys = joint.PARAMETERS if model == "strong_screening" else joint.PARAMETERS[:7]
    p = np.array([row["parameters"][k] for k in keys])
    de, nnu = None, joint.STANDARD
    if model != "lcdm":
        late = fit.late_solution(model, p, 1, **joint.background_options(point, fit.M_NU))
        require(joint.min_density(late) > 0, "Invalid PPF table")
        de, nnu = fit.ppf_table(late), nnu + point["delta_N_eff_total"]
    bg = camb.get_background(fit.camb_params(p, de, mnu=fit.M_NU, nnu=nnu))
    derived = bg.get_derived_params()
    require(abs(derived["zeq"] - row["z_eq"]) < 1e-4 and abs(derived["rdrag"] - row["r_drag_Mpc"]) < 1e-3,
            f"Background mismatch for {model}")
    return bg


def scores(distance):
    # fit_v8.load_supernovae already projects out one common magnitude per sample.
    return {name: float(np.sum(fit.sn_residual(name, distance)**2)) for name in SAMPLES}


def compute(data: Path) -> dict:
    import camb

    source = joint.OUTPUT.read_bytes()
    record = json.loads(source)
    require(camb.__version__ == record["camb"] == "1.6.0", "Use CAMB 1.6.0")
    hashes = {name: hashlib.sha256((data / name).read_bytes()).hexdigest() for name in fit.SOURCES}
    require(hashes == {k: v[1] for k, v in fit.SOURCES.items()}, "V8 data checksum mismatch")
    planck = "planck2018_plik_lite_lensing_desi_dr2.npz"
    require(record["sha256"] == hashes[planck], "Planck + DESI data mismatch")
    fit.load_planck(data / planck)
    fit.load_supernovae(data)
    validation = fit.validate()  # separate SN-only controls, never used to set model parameters

    rows = fixed_fits(record)
    chi2 = {}
    for model, row in rows.items():
        bg = geometry(model, row, record["points"][POINT])
        chi2[model] = scores(bg.comoving_radial_distance)
        # Independent interpolation check on a finer version of the V8 grid.
        grid = np.linspace(0, 2.4, 6001)
        distance = bg.comoving_radial_distance(grid)
        check = scores(lambda z: np.interp(z, grid, distance))
        require(max(abs(check[k] - chi2[model][k]) for k in SAMPLES) < 0.001, "Check SN distances")

    samples = {}
    for name in SAMPLES:
        values = {m: chi2[m][name] for m in rows}
        samples[name] = {"n": len(fit.SUPERNOVAE[name][0]), "chi2": values,
                         "delta_chi2_vs_lcdm": {m: v - values["lcdm"] for m, v in values.items() if m != "lcdm"}}
    return {"point": POINT, "mnu_eV": fit.M_NU, "camb": camb.__version__,
            "note": "Fixed Planck + DESI fits (mixed E1_1 or LCDM), only the magnitude offset profiled. "
                    "Samples used in V8; not blind. Compare separately, do not add.",
            "joint_radiation_sha256": hashlib.sha256(source).hexdigest(), "sha256": hashes,
            "validation": validation, "samples": samples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compute(args.data), indent=2, allow_nan=False) + "\n")
