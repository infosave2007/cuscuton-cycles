#!/usr/bin/env python3
"""One-dimensional diagnostic between the fixed E1_1 fits, not an optimization."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import class_radiation as cr
    from . import supernova_holdout as sn
else:
    import class_radiation as cr
    import supernova_holdout as sn

from scipy.optimize import brentq

from cuscuton_common import require

OUTPUT = cr.OUTPUT.with_name("screening_path.json")
GRID = tuple(i / 8 for i in range(9))


def interpolate(weak, strong, t):
    """Linear interpolation in s, not ln(s); H0 here is only a shooting guess."""
    require(0 <= t <= 1, "Interpolation only")
    s = (1 - t) * 1e-3 + t * math.exp(strong["ln_x_s_over_x0"])
    return {**{k: (1 - t) * weak[k] + t * strong[k] for k in cr.joint.PARAMETERS[:7]},
            "c_de": (1 - t) * 1.3 + t * strong["c_de"], "ln_x_s_over_x0": math.log(s)}


def geometry(par, point):
    """CLASS background for the acoustic angle and SN distances, before perturbations."""
    from classy import Class

    opts = {"h": par["H0"] / 100, "omega_b": par["omega_b_h2"], "omega_cdm": par["omega_c_h2"],
            "N_ncdm": 1, "m_ncdm": cr.likelihood.M_NU, "T_ncdm": 0.71611, "tau_reio": par["tau"],
            "Neff": cr.joint.STANDARD + (point["delta_N_eff_total"] if point else 0.0)}
    with TemporaryDirectory() as folder:
        if point:
            table = Path(folder) / "path.dat"
            cr.v9.write_table(table, cr.field_table(par, point, 2001))
            opts.update(Omega_Lambda=0, fluid_equation_of_state="cuscuton", cuscuton_file=str(table), use_ppf="no")
        cosmo = Class()
        cosmo.set(opts)
        cosmo.compute(["thermodynamics"])
        try:
            angle = float(cosmo.theta_star_100)
            bg = cosmo.get_background()
            z = bg["z"][::-1]
            near = z < 3
            distance = cr.v9.CubicSpline(z[near], bg["comov. dist."][::-1][near])
            return angle, distance
        finally:
            cosmo.struct_cleanup()
            cosmo.empty()


def sample(job):
    t, par, point, angle, u = job
    if t not in (0.0, 1.0):
        def error(h0):
            return geometry({**par, "H0": h0}, point)[0] - angle

        par["H0"] = brentq(error, par["H0"] - 4, par["H0"] + 4, xtol=1e-6)
    value = geometry(par, point)[0]
    require(abs(value - angle) < 1e-7, "Acoustic angle drift")
    result = cr.evaluate((f"t={t}", "modulated", par, point, u))
    return {"t": t, "parameters": par, "theta_star_100": value, "chi2": result["chi2"],
            "parts": result["parts"], "D2": result["TT_2_to_10"][0]}


def compute(data, workers):
    source = cr.OUTPUT.read_bytes()
    record = json.loads(source)
    models = record["models"]
    for name, (_, sha) in sn.fit.SOURCES.items():
        require(hashlib.sha256((data / name).read_bytes()).hexdigest() == sha, "Unexpected data: " + name)
    bundle = data / "planck2018_plik_lite_lensing_desi_dr2.npz"
    point = json.loads((cr.joint.ROOT / "vmf_comparison.json").read_text())["points"]["E1_1"]
    weak, strong = (models[m]["parameters"] for m in ("benchmark", "strong_screening"))
    u = record["field_response"]["benchmark"]["u_per_ad"]
    require(abs(u - record["field_response"]["strong_screening"]["u_per_ad"]) < 1e-8, "Varying modulation")
    a, b = geometry(weak, point)[0], geometry(strong, point)[0]
    jobs = [(t, interpolate(weak, strong, t), point, (1 - t) * a + t * b, u) for t in GRID]
    with get_context("spawn").Pool(workers, initializer=cr.likelihood.load_planck, initargs=(bundle,)) as pool:
        rows = pool.map(sample, jobs, chunksize=1)
    for row, name in zip((rows[0], rows[-1]), ("benchmark", "strong_screening")):
        require(abs(row["chi2"] - models[name]["modulated"]["chi2"]) < 0.01, "Endpoint failed: " + name)
    # No SN information used to construct the path or shoot for H0.
    sn.fit.load_supernovae(data)
    control = sn.scores(geometry(models["lcdm"]["parameters"], None)[1])
    for row in rows:
        values = sn.scores(geometry(row["parameters"], point)[1])
        row["delta_planck_desi"] = row["chi2"] - models["lcdm"]["control"]["chi2"]
        row["delta_sn"] = {key: values[key] - control[key] for key in sn.SAMPLES}
    return {"note": "Fixed E1_1 interpolation, linear in s and 100 theta_star. No SN tuning or intermediate cycle refits.",
            "class_record_sha256": hashlib.sha256(source).hexdigest(), "lcdm_sn": control, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compute(args.data, args.jobs), indent=2, allow_nan=False) + "\n")
