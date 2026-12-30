#!/usr/bin/env python3
"""Fit the V8 dark energy to Planck 2018, DESI DR2 and supernovae. Not run by CI.

Needs camb==1.6.0 and the files in SOURCES (about 100 MB), see README.md here:

    python fit_v8.py --data DIR --download   # fetch into DIR, check SHA-256
    python fit_v8.py --data DIR              # validate, fit, write ../data/v8_likelihood_fits.json

Planck: plik-lite TTTEEE, two low-l TT bins, lensing; the polarization data at l<30
are replaced by tau=0.0544+-0.0073. Sum m_nu=0.06 eV. Dark energy enters CAMB as a
w(a) table with PPF perturbations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import urllib.parse
import urllib.request
from multiprocessing import get_context
from pathlib import Path

for _name in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np  # noqa: E402
from scipy.integrate import cumulative_trapezoid  # noqa: E402
from scipy.optimize import least_squares, minimize_scalar  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import research_lqc_cuscuton_v8_data_comparison as v8  # noqa: E402

VMF = "https://raw.githubusercontent.com/infosave2007/vmf/cf2aa70467d1425c8be3cbbcec51ad7cfb8dbf4d/verification/data/"
SN = "https://raw.githubusercontent.com/CobayaSampler/sn_data/61d96434cafc2770928322c38e5a750e686368ae/"
SOURCES = {
    "planck2018_plik_lite_lensing_desi_dr2.npz": (VMF, "339a1f0e99b78de36c1a3a62c327c2a9b8add6ab9dc521b1885f65f7f724cd53"),
    "PantheonPlus/Pantheon+SH0ES.dat": (SN, "1cb0fc379ef066afdc2ffd1857681cc478024570d8a3eba284fb645775198cf8"),
    "PantheonPlus/Pantheon+SH0ES_STAT+SYS.cov": (SN, "abf806d966485e64afdb359c87bffc0ecc00d05eff0a31ced66f247385df0fdc"),
    "Union3/lcparam_full.txt": (SN, "a840fe71c606bda11b869dbfcacc21c0199a5dc393f3790d10a7b58de97deae7"),
    "Union3/mag_covmat.txt": (SN, "64c79abd24bf5154bc1e38ad0c031e31dd6247cdcc5ca930829698169809a146"),
    "DESY5/DES-SN5YR_HD.csv": (SN, "95ab1e9f5460a056de37d2b4e28df73ce0c7fd471baba9fb37f1667f41b7901c"),
    "DESY5/covsys_000.txt": (SN, "a9e8deeb219375dcb507eaff261eede8314175729be41dae18235a817f68a474"),
    "DES-Dovekie/DES-Dovekie_HD.csv": (SN, "c614821f2108f97279b753d1376b4200006ab0e95ab218d081db733fe7afd372"),
    "DES-Dovekie/covtot_inv_000.npz": (SN, "ffd3124b32148b1372bd95fda9299269f0352a9f8eee02d416c610e38495463b"),
}
COMBINATIONS = ("planck_desi", "planck_desi_pantheonplus", "planck_desi_union3", "planck_desi_desy5", "planck_desi_dovekie")
# Published flat-LCDM Omega_m from supernovae alone, used as a check of the SN likelihoods.
SN_ONLY = {"pantheonplus": (0.334, 0.018), "desy5": (0.352, 0.017), "dovekie": (0.330, 0.015)}
TAU, CAL = (0.0544, 0.0073), (1.0, 0.0025)
M_NU = 0.06
BASE = np.array([66.8, 0.0224, 0.1192, 0.967, 2.11, 0.058, 1.0])  # H0, ob h2, oc h2, n_s, 1e9 A_s, tau, calibration
STEP = np.array([0.6, 0.00015, 0.001, 0.004, 0.03, 0.007, 0.0025])
PLANCK, SUPERNOVAE = {}, {}


def root(inverse_covariance):
    return np.linalg.cholesky(0.5 * (inverse_covariance + inverse_covariance.T)).T


def load_planck(path: Path) -> None:
    z = np.load(path, allow_pickle=False)
    PLANCK.update({k: z[k] for k in z.files})
    cov = PLANCK["plik_covmat"]
    PLANCK["W_plik"] = root(np.linalg.inv(0.5 * (cov + cov.T)))
    PLANCK["W_lens"], PLANCK["W_desi"] = (root(np.linalg.inv(PLANCK[n])) for n in ("lens_cov", "desi_cov"))


def add_supernovae(name, z_cmb, z_hel, magnitude, inverse_covariance):
    """Whiten and project out the common magnitude offset."""
    W = root(inverse_covariance)
    u = W @ np.ones(len(magnitude))
    u /= np.linalg.norm(u)
    SUPERNOVAE[name] = (z_cmb, z_hel, magnitude, W - np.outer(u, u @ W))


def load_supernovae(root_dir: Path) -> None:
    lines = [r.split() for r in (root_dir / "PantheonPlus/Pantheon+SH0ES.dat").read_text().splitlines() if r.strip()]
    col = {n: np.array([float(r[lines[0].index(n)]) for r in lines[1:]]) for n in ("zHD", "zHEL", "m_b_corr")}
    cov = np.loadtxt(root_dir / "PantheonPlus/Pantheon+SH0ES_STAT+SYS.cov", skiprows=1).reshape(len(col["zHD"]), -1)
    use = col["zHD"] > 0.01
    add_supernovae("pantheonplus", *(col[n][use] for n in ("zHD", "zHEL", "m_b_corr")), np.linalg.inv(cov[np.ix_(use, use)]))

    def table(path, names):
        with open(path, newline="") as stream:
            rows = list(csv.DictReader(stream))
        return [np.array([float(r[n]) for r in rows]) for n in names]

    z, zh, mu, err = table(root_dir / "DESY5/DES-SN5YR_HD.csv", ("zHD", "zHEL", "MU", "MUERR_FINAL"))
    cov = np.loadtxt(root_dir / "DESY5/covsys_000.txt", skiprows=1).reshape(len(z), -1)
    add_supernovae("desy5", z, zh, mu, np.linalg.inv(cov + np.diag(err**2)))
    z, zh, mu = table(root_dir / "DES-Dovekie/DES-Dovekie_HD.csv", ("zHD", "zHEL", "MU"))
    upper = np.load(root_dir / "DES-Dovekie/covtot_inv_000.npz", allow_pickle=False)["cov"].astype(float)
    inverse = np.zeros((len(z), len(z)))
    inverse[np.triu_indices(len(z))] = upper
    add_supernovae("dovekie", z, zh, mu, inverse + np.triu(inverse, 1).T)
    rows = [r.split() for r in (root_dir / "Union3/lcparam_full.txt").read_text().splitlines() if r.strip() and r[0] != "#"]
    z, zh, mb = (np.array([float(r[i]) for r in rows]) for i in (1, 2, 4))
    cov = np.loadtxt(root_dir / "Union3/mag_covmat.txt", skiprows=1).reshape(len(z), -1)
    add_supernovae("union3", z, zh, mb, np.linalg.inv(cov))


def sn_residual(name, distance):
    z, zh, mag, W = SUPERNOVAE[name]
    return W @ (5 * np.log10((1 + zh) * distance(z)) - mag)


def plik_bins(tt, te, ee):
    """Arrays of D_l indexed by l."""
    ell = np.arange(len(tt))
    f = np.zeros(len(tt))
    f[2:] = 2 * np.pi / (ell[2:] * (ell[2:] + 1))
    lo, hi, w = PLANCK["plik_blmin"], PLANCK["plik_blmax"], PLANCK["plik_bweight"]
    return np.concatenate([[w[lo[i]:hi[i] + 1] @ (d * f)[lo[i] + 30:hi[i] + 31] for i in range(n)]
                           for d, n in ((tt, 215), (te, 199), (ee, 199))])


def dark_energy(model, p, delta0):
    """CAMB dark energy; returns None for LCDM."""
    from camb.dark_energy import DarkEnergyPPF

    if model == "lcdm":
        return None
    if model == "cpl":
        return DarkEnergyPPF(w=p[7], wa=p[8])
    return ppf_table(late_solution(model, p, delta0))


def ppf_table(late):
    from camb.dark_energy import DarkEnergyPPF

    keep = late["N"] > -3.0  # constant density earlier, where dark energy is negligible
    a, w = np.exp(late["N"][keep]), late["w"][keep]
    out = DarkEnergyPPF()
    out.set_w_a_table(np.concatenate([[1e-6, 0.97 * a[0]], a]), np.concatenate([[-1, -1], w]))
    return out


def late_solution(model, p, delta0, *, mnu=M_NU, **background):
    h = p[0] / 100
    omega_m = (p[1] + p[2] + mnu / 93.14) / h**2
    s = math.exp(p[8]) if model == "strong_screening" else 1e-3
    c_de = 1.3 if model == "benchmark" else abs(p[7])
    return v8.late_universe(omega_m, h, c_de, s, delta0, **background)


def camb_params(p, de, *, mnu=M_NU, nnu=3.044):
    import camb

    P = camb.CAMBparams()
    P.set_cosmology(H0=p[0], ombh2=p[1], omch2=p[2], mnu=mnu, omk=0, tau=p[5], nnu=nnu)
    if de is not None:
        P.DarkEnergy = de
    P.InitPower.set_params(As=p[4] * 1e-9, ns=p[3])
    P.set_for_lmax(2600, lens_potential_accuracy=1)
    P.NonLinear = camb.model.NonLinear_both
    return P


def residuals(p, model, data, delta0, full=False):
    import camb

    P = camb_params(p, dark_energy(model, p, delta0))
    if full:
        P.set_matter_power(redshifts=[0.0], kmax=2.0)
    r = camb.get_results(P)
    parts, derived = residual_parts(p, data, r)
    if full:
        return {n: float(v @ v) for n, v in parts.items()}, float(r.get_sigma8_0()), derived
    return np.concatenate(list(parts.values()))


def residual_parts(p, data, r):
    """Whitened blocks and derived parameters from the same CAMB calculation."""
    cl = r.get_total_cls(2600, CMB_unit="muK")
    cal2 = p[6]**2
    parts = {"plik_lite": PLANCK["W_plik"] @ (PLANCK["plik_X_data"] - plik_bins(cl[:, 0], cl[:, 3], cl[:, 1]) / cal2)}
    ell = np.arange(2, len(cl))
    c_tt = cl[2:, 0] * 2 * np.pi / (ell * (ell + 1))
    low = []
    for i in range(2):
        s = slice(PLANCK["lowl_blmin"][i], PLANCK["lowl_blmax"][i] + 1)
        low.append((PLANCK["lowl_X_data"][i] - PLANCK["lowl_bweight"][s] @ c_tt[s] / cal2) / PLANCK["lowl_X_sig"][i])
    parts["low_TT"] = np.array(low)
    pp = r.get_lens_potential_cls(2600)[:, 0]
    lens = [PLANCK[f"lens_win_w_{i}"] @ pp[PLANCK[f"lens_win_ell_{i}"]] + PLANCK[f"lens_dwin_w_{i}"] @ pp[PLANCK[f"lens_dwin_ell_{i}"]]
            - PLANCK["lens_fid_corr"][i - 1] for i in range(1, 10)]
    parts["lensing"] = PLANCK["W_lens"] @ (PLANCK["lens_bandpowers"] - np.array(lens))
    derived = r.get_derived_params()
    bao = []
    for z, kind in zip(PLANCK["desi_z"], PLANCK["desi_qty"]):
        dm, dh = r.comoving_radial_distance(float(z)), 299792.458 / r.hubble_parameter(float(z))
        bao.append({"DM_over_rs": dm, "DH_over_rs": dh, "DV_over_rs": (z * dm * dm * dh)**(1 / 3)}[str(kind)] / derived["rdrag"])
    parts["desi_dr2"] = PLANCK["W_desi"] @ (np.array(bao) - PLANCK["desi_val"])
    name = data.removeprefix("planck_desi").strip("_")
    if name:
        grid = np.linspace(0, 2.4, 1500)
        chi = r.comoving_radial_distance(grid)
        parts["supernovae"] = sn_residual(name, lambda z: np.interp(z, grid, chi))
    parts["priors"] = np.array([(p[5] - TAU[0]) / TAU[1], (p[6] - CAL[0]) / CAL[1]])
    return parts, derived


STARTS = {
    "lcdm": ([], []), "benchmark": ([], []), "weak_screening": ([1.2], [0.25]),
    "cpl": ([-0.75, -0.9], [0.12, 0.5]), "strong_screening": ([1.6, 0.7], [0.15, 0.15]),
}


def fit(job):
    model, data, delta0 = job
    extra, steps = STARTS[model]
    x0, sc = np.array([*BASE, *extra]), np.array([*STEP, *steps])
    if data == "planck_desi":
        x0[0] = 64.7 if extra[1:] else 68.0
    elif model == "lcdm":
        x0[0] = 68.1
    f = lambda u: residuals(x0 + u * sc, model, data, delta0)  # noqa: E731
    jac = lambda u: np.column_stack([(f(u + 0.15 * e) - f(u - 0.15 * e)) / 0.3 for e in np.eye(len(sc))])  # noqa: E731
    sol = least_squares(f, np.zeros(len(sc)), jac=jac, xtol=1e-4, ftol=1e-7, max_nfev=14)
    p = x0 + sol.x * sc
    parts, sigma8, derived = residuals(p, model, data, delta0, full=True)
    error = np.sqrt(np.diag(np.linalg.inv(sol.jac.T @ sol.jac))) * sc
    h = p[0] / 100
    out = {"data": data, "model": model, "extra_parameters": len(extra), "chi2": float(sum(parts.values())), "chi2_parts": parts,
           "omega_m": float((p[1] + p[2] + M_NU / 93.14) / h**2), "h": float(h), "h_error": float(error[0] / 100),
           "omega_b_h2": float(p[1]), "omega_c_h2": float(p[2]), "n_s": float(p[3]), "A_s_1e9": float(p[4]), "tau": float(p[5]),
           "sigma8": sigma8, "r_drag_Mpc": float(derived["rdrag"])}
    if model == "cpl":
        out.update(w0=float(p[7]), wa=float(p[8]), w0_error=float(error[7]), wa_error=float(error[8]))
    elif model != "lcdm":
        out.update(delta0=delta0, c_de=1.3 if model == "benchmark" else float(abs(p[7])), x_s_over_x0=1e-3)
        if extra:
            out["c_de_error"] = float(error[7])
        if model == "strong_screening":
            out.update(x_s_over_x0=float(math.exp(p[8])), ln_x_s_error=float(error[8]))
    print(json.dumps(out), flush=True)
    return out


def validate() -> dict:
    lead = np.zeros(int(PLANCK["plik_test_ls"][0]))
    spectra = [np.concatenate([lead, PLANCK[n]]) for n in ("plik_test_Dltt", "plik_test_Dlte", "plik_test_Dlee")]
    v = PLANCK["W_plik"] @ (PLANCK["plik_X_data"] - plik_bins(*spectra))
    loglike = float(-0.5 * v @ v)
    if abs(loglike + 291.33481235418) > 1e-6:
        raise RuntimeError(f"plik-lite test spectrum: {loglike}")
    grid, alone = np.linspace(0, 2.5, 20001), {}
    for name in SUPERNOVAE:
        def chi2(om):
            chi = cumulative_trapezoid(1 / np.sqrt(om * (1 + grid)**3 + 1 - om), grid, initial=0)
            return float(np.sum(sn_residual(name, lambda z: np.interp(z, grid, chi))**2))  # noqa: B023
        best = minimize_scalar(chi2, bounds=(0.1, 0.6), method="bounded").x
        alone[name] = float(best)
        if name in SN_ONLY and abs(best - SN_ONLY[name][0]) > 0.25 * SN_ONLY[name][1]:
            raise RuntimeError(f"{name}: supernova-only Omega_m={best}")
    return {"plik_lite_test_loglike": loglike, "plik_lite_reference_loglike": -291.33481235418,
            "supernova_only_omega_m": alone, "published_supernova_only_omega_m": {n: v[0] for n, v in SN_ONLY.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Fetch missing files, check them and stop.")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--out", type=Path, default=v8.FITS_JSON)
    args = parser.parse_args()
    for name, (base, digest) in SOURCES.items():
        path = args.data / name
        if args.download and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(base + urllib.parse.quote(name)) as stream:
                path.write_bytes(stream.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Checksum mismatch: {path}")
    if args.download:
        return
    import camb

    load_planck(args.data / next(iter(SOURCES)))
    load_supernovae(args.data)
    checks = validate()
    print(json.dumps(checks), flush=True)
    jobs = [("benchmark", "planck_desi", 1.0)]
    for data in COMBINATIONS:
        jobs += [(m, data, 1.0) for m in ("lcdm", "cpl", "weak_screening", "strong_screening")] + [("strong_screening", data, 0.3)]
    # fork shares the loaded tables with the workers (Linux, macOS).
    with get_context("fork").Pool(args.jobs) as pool:
        fits = pool.map(fit, jobs, chunksize=1)
    payload = {
        "generator": "verification/likelihood/fit_v8.py", "camb_version": camb.__version__,
        "data_combinations": list(COMBINATIONS), "sha256": {n: d for n, (_, d) in SOURCES.items()},
        "validation": checks, "fits": fits,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
