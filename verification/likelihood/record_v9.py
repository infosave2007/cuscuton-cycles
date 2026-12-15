#!/usr/bin/env python3
"""Check the patched CLASS at one point and collect the mcmc_v9.py results for module V9."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import mcmc_v9 as m

OUT = m.HERE.parent / "data" / "v9_class_posteriors.json"
# V8 best point for Planck + DESI DR2, delta_0=1
POINT = {"omega_m": 0.3409, "h": 0.6465, "c_de": 1.69555, "x_s_over_x0": 2.28207}


def class_check(work: Path) -> dict:
    """z=3 to 0 growth, potential and low multipoles with the model's equations and with PPF."""
    from classy import Class

    h, omega_m = POINT["h"], POINT["omega_m"]
    k0, table, runs = h / m.HUBBLE, work / "check.dat", {}
    m.write_table(table, m.late_table(omega_m, h, POINT["c_de"], POINT["x_s_over_x0"], 1.0, 4001)[2])
    for name, ppf in (("cuscuton", "no"), ("ppf", "yes")):
        cosmo = Class()
        # massless neutrinos, as in V6
        cosmo.set({"h": h, "omega_b": 0.0224, "omega_cdm": omega_m * h * h - 0.0224, "N_ur": 3.044, "n_s": 0.966, "A_s": 2.1e-9,
                   "tau_reio": 0.055, "output": "tCl,pCl,lCl,mPk,mTk", "lensing": "yes", "z_max_pk": 3.5, "P_k_max_h/Mpc": 1.0,
                   "Omega_Lambda": 0, "fluid_equation_of_state": "cuscuton", "cuscuton_file": str(table), "use_ppf": ppf})
        cosmo.compute()
        transfer = [cosmo.get_transfer(z) for z in (3.0, 0.0)]
        cl = cosmo.lensed_cl(30)
        runs[name] = {
            "growth": lambda k, c=cosmo: math.sqrt(c.pk_lin(k * k0, 0.0) / c.pk_lin(k * k0, 3.0)),
            "potential": lambda k, t=transfer: float(np.divide(*[np.interp(k * k0 / h, x["k (h/Mpc)"], x["phi"]) for x in t[::-1]])),
            "low": [float(cl["tt"][ell] * ell * (ell + 1) / 2 / math.pi * m.T_CMB_MUK**2) for ell in range(2, 11)]}
    rows = [{"k_over_k0": k, "growth": runs["cuscuton"]["growth"](k), "ppf_growth": runs["ppf"]["growth"](k),
             "potential_ratio": runs["cuscuton"]["potential"](k), "ppf_potential_ratio": runs["ppf"]["potential"](k)}
            for k in (1.0, 3.0, 10.0, 30.0)]
    return {"parameters": POINT, "rows": rows,
            "low_multipoles_muK2": {"l": list(range(2, 11)), "cuscuton": runs["cuscuton"]["low"], "ppf": runs["ppf"]["low"]}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="--work directory of mcmc_v9.py")
    parser.add_argument("results", type=Path, nargs="+", help="--output files of mcmc_v9.py, LCDM first")
    args = parser.parse_args()
    rng = np.random.default_rng(9)
    rows = [r for path in args.results for r in json.loads(path.read_text())]
    for r in rows:
        if r["model"] == "lcdm":
            continue
        saved = np.load(args.work / f"posterior_{r['model']}_{r['delta0']:g}_{r['data']}.npz")
        pick = rng.choice(len(saved["weights"]), 500, p=saved["weights"] / saved["weights"].sum())
        # Omega_m, h, c_de, x_s/x_0
        r["samples"] = np.column_stack([saved["derived"][pick][:, [1, 0]], saved["points"][pick][:, 7:9]]).round(6).tolist()
    payload = {
        "note": "CLASS v3.4.5 with class_v9_cuscuton.patch; Planck 2018 plik-lite, TT l<30, lensing, tau prior; DESI DR2; "
                "sum m_nu=0.06 eV. Flat priors: 0<c_de<2.4, 0<x_s/x_0<7 (3.4 and 10 for delta0=0.3), acoustic angle, omega_b, omega_c, n_s, A_s exp(-2 tau).",
        "class_check": class_check(args.work.resolve()), "posteriors": rows}
    OUT.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(payload["class_check"], indent=1))


if __name__ == "__main__":
    main()
