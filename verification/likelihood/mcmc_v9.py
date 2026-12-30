#!/usr/bin/env python3
"""Full parameter errors for V9 with the cuscuton perturbations solved in CLASS.

Needs classy built from CLASS v3.4.5 with class_v9_cuscuton.patch (see README.md)
and the data files of fit_v8.py. Stages:

  sample   exact likelihood vectors on training points (cached in --work)
  mcmc     fit of an emulator, Metropolis chains, exact importance weights

The emulator is a polynomial for the whitened residual vector. Its only role is
to propose points: the quoted numbers use weights exp(-(chi2_exact-chi2_emulator)/2).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import fit_v8 as likelihood  # noqa: E402
import research_lqc_cuscuton_v4_hot_big_bang as v4  # noqa: E402
import research_lqc_cuscuton_v8_data_comparison as v8  # noqa: E402

N_MIN = -7.0
T_CMB_MUK = 2.7255e6
HUBBLE = 2997.92458
SN_SETS = ("pantheonplus", "union3", "desy5", "dovekie")
BLOCKS = ("plik", "low_TT", "lensing", "desi_dr2", "priors", *SN_SETS)
# 100 theta, omega_b, omega_c, n_s, 1e9 A_s exp(-2 tau), tau, calibration, c_de, x_s/x_0, delta_0
NAMES = ("theta100", "omega_b", "omega_c", "n_s", "A_s_exp", "tau", "calibration", "c_de", "x_s_over_x0", "delta0")
CENTRE = np.array([1.0391, 0.0224, 0.1192, 0.967, 1.879, 0.058, 1.0005])
WIDTH = np.array([0.0004, 0.00015, 0.0010, 0.004, 0.011, 0.007, 0.0025])
BOX = {"c_de": (0.0, 2.4), "x_s_over_x0": (0.0, 7.0)}
MODELS = {"lcdm": 7, "strong_screening": 9}
DATA = WORK = Path(".")


def late_table(omega_m, h, c_de, s, delta0, rows=2001, *,
               phi_freeze=v8.PHI_FREEZE, omega_r_h2=v8.OMEGA_R_H2):
    """Background of the scalar plus cuscuton in units H0=1 (V8 late universe)."""
    late = v8.late_universe(omega_m, h, c_de, s, delta0, phi_freeze=phi_freeze, omega_r_h2=omega_r_h2)
    omega_r = late["omega_r"]
    shape = v4.make_periodic_hbb_potential(V_DE=late["V_DE_over_x0"], c_de=c_de)

    def screened(x):
        return 2 * delta0 * math.exp(-min(x / s, 700.0))

    def rhs(N, y):
        V, slope = shape(y[0])
        matter, radiation = omega_m * math.exp(-3 * N), omega_r * math.exp(-4 * N)
        x = v8.solve_hubble(matter + radiation + V, y[1] ** 2 / 6, s, delta0)
        source = 3 * matter + 4 * radiation + y[1] ** 2 * x
        return [y[1], -(3 - 0.5 * source / (x * (1 + screened(x)))) * y[1] - 3 * slope / x]

    N = np.linspace(N_MIN, 0.0, rows)
    phi, velocity = solve_ivp(rhs, (N_MIN, 0.0), [phi_freeze, 0.0], t_eval=N, rtol=1e-9, atol=1e-12).y
    matter, radiation = omega_m * np.exp(-3 * N), omega_r * np.exp(-4 * N)
    V = np.array([shape(p) for p in phi])
    step = 1e-5
    curvature = np.array([(shape(p + step)[1] - shape(p - step)[1]) / (2 * step) for p in phi])
    x = np.array([v8.solve_hubble(m + r + v, q * q / 6, s, delta0) for m, r, v, q in zip(matter, radiation, V[:, 0], velocity)])
    screen = 2 * delta0 * np.exp(-np.minimum(x / s, 700.0))
    dx = -(3 * matter + 4 * radiation + velocity**2 * x) / (1 + screen)
    rho = x - matter - radiation
    # rho may be negative early: the screening offset then exceeds V
    pressure = -rho - (dx + 3 * matter + 4 * radiation) / 3
    return N, x, np.column_stack([rho / rho[-1], pressure / rho[-1], CubicSpline(N, pressure)(N, 1) / rho[-1], velocity * np.sqrt(x),
                                  3 * V[:, 1], 3 * curvature, screen * dx / 3])


def write_table(path, columns):
    with open(path, "w") as stream:
        stream.write(f"{len(columns)} {N_MIN}\n")
        np.savetxt(stream, columns, fmt="%.12e")


def acoustic_angle(h, p, model):
    """Approximate 100 r_s(z*)/D_M(z*); only a smooth coordinate, CLASS does not use it."""
    omega_m = (p[1] + p[2] + likelihood.M_NU / 93.14) / h**2
    b = p[1]
    g1, g2 = 0.0783 * b**-0.238 / (1 + 39.5 * b**0.763), 0.560 / (1 + 21.1 * b**1.81)
    z_star = 1048 * (1 + 0.00124 * b**-0.738) * (1 + g1 * (omega_m * h * h) ** g2)
    omega_r = 4.183e-5 / h**2
    N = np.linspace(-math.log1p(z_star), 0.0, 1500)
    x = omega_m * np.exp(-3 * N) + omega_r * np.exp(-4 * N)
    if model == "lcdm":
        x = x + 1 - omega_m - omega_r
    else:
        grid, table_x, columns = late_table(omega_m, h, p[7], max(p[8], 1e-3), p[9], 301)
        dark = (table_x[-1] - omega_m - v8.late_universe(omega_m, h, p[7], max(p[8], 1e-3), p[9])["omega_r"])
        x = x + dark * np.interp(N, grid, columns[:, 0])
    distance = np.trapezoid(np.exp(-N) / np.sqrt(x), N)
    ratio = 31500 * b * (2.7255 / 2.7) ** -4
    log_a = np.linspace(-20.0, -math.log1p(z_star), 3000)
    a = np.exp(log_a)
    sound = np.trapezoid(1 / (a * np.sqrt(3 * (1 + ratio * a)) * np.sqrt(omega_m / a**3 + omega_r / a**4)), log_a)
    return 100 * sound / distance


def hubble_parameter(p, model):
    """h for a given acoustic angle; steps upwards because steep potentials have no solution at high h."""
    low = 0.45
    while low < 1.0:
        if acoustic_angle(low + 0.05, p, model) > p[0]:
            return brentq(lambda v: acoustic_angle(v, p, model) - p[0], low, low + 0.05, xtol=1e-6)
        low += 0.05
    raise ValueError("h outside 0.45-1")


def exact(p, model, perturbations="cuscuton", extra=None, observables=False):
    """Whitened residual vector of all data blocks, and h, Omega_m, sigma8."""
    from classy import Class

    h = hubble_parameter(p, model)
    omega_m = (p[1] + p[2] + likelihood.M_NU / 93.14) / h**2
    settings = {"h": h, "omega_b": p[1], "omega_cdm": p[2], "n_s": p[3], "A_s": p[4] * math.exp(2 * p[5]) * 1e-9,
                "tau_reio": p[5], "N_ur": 2.0308, "N_ncdm": 1, "m_ncdm": likelihood.M_NU, "T_ncdm": 0.71611,
                "output": "tCl,pCl,lCl,mPk", "lensing": "yes", "l_max_scalars": 2550, "non_linear": "hmcode",
                "P_k_max_h/Mpc": 5.0, **(extra or {})}
    if model != "lcdm":
        name = WORK / f"background_{os.getpid()}.dat"
        write_table(name, late_table(omega_m, h, p[7], max(p[8], 1e-3), p[9])[2])
        settings.update({"Omega_Lambda": 0, "fluid_equation_of_state": "cuscuton", "cuscuton_file": str(name),
                         "use_ppf": "yes" if perturbations == "ppf" else "no"})
    cosmo = Class()
    cosmo.set(settings)
    cosmo.compute()
    try:
        vector, low_tt = class_blocks(cosmo, p[5], p[6], SN_SETS)
        derived = np.array([h, omega_m, cosmo.sigma8()])
        if observables:
            return vector, derived, {"D_l_TT": low_tt}
        return vector, derived
    finally:
        cosmo.struct_cleanup()
        cosmo.empty()


def class_blocks(cosmo, tau, cal, sn_sets=()):
    """Whiten V9 blocks and return uncalibrated low-l TT from the same CLASS run."""
    data, calibration = likelihood.PLANCK, cal ** 2
    cl = cosmo.lensed_cl(2520)
    ell = cl["ell"]
    f = ell * (ell + 1) / 2 / math.pi * T_CMB_MUK**2
    plik = data["W_plik"] @ (data["plik_X_data"] - likelihood.plik_bins(cl["tt"] * f, cl["te"] * f, cl["ee"] * f) / calibration)
    c_tt, low = cl["tt"][2:] * T_CMB_MUK**2, []
    for i in range(2):
        part = slice(data["lowl_blmin"][i], data["lowl_blmax"][i] + 1)
        low.append((data["lowl_X_data"][i] - data["lowl_bweight"][part] @ c_tt[part] / calibration) / data["lowl_X_sig"][i])
    pp = cosmo.raw_cl(2520)["pp"]
    ell = np.arange(len(pp))
    pp = np.concatenate([pp * (ell * (ell + 1.0)) ** 2 / 2 / math.pi, np.zeros(200)])
    bands = [data[f"lens_win_w_{i}"] @ pp[data[f"lens_win_ell_{i}"]] + data[f"lens_dwin_w_{i}"] @ pp[data[f"lens_dwin_ell_{i}"]]
             - data["lens_fid_corr"][i - 1] for i in range(1, 10)]
    background = cosmo.get_background()
    z = background["z"][::-1]
    near = z < 3
    distance = CubicSpline(z[near], background["comov. dist."][::-1][near])
    hubble = CubicSpline(z[near], background["H [1/Mpc]"][::-1][near])
    drag, bao = cosmo.rs_drag(), []
    for zz, kind in zip(data["desi_z"], data["desi_qty"]):
        dm, dh = float(distance(zz)), 1 / float(hubble(zz))
        bao.append({"DM_over_rs": dm, "DH_over_rs": dh, "DV_over_rs": (zz * dm * dm * dh) ** (1 / 3)}[str(kind)] / drag)
    vector = {"plik": plik, "low_TT": np.array(low), "lensing": data["W_lens"] @ (data["lens_bandpowers"] - np.array(bands)),
              "desi_dr2": data["W_desi"] @ (np.array(bao) - data["desi_val"]),
              "priors": np.array([(tau - likelihood.TAU[0]) / likelihood.TAU[1], (cal - 1) / 0.0025])}
    vector.update({n: likelihood.sn_residual(n, distance) for n in sn_sets})
    return vector, (cl["tt"] * f)[:31].tolist()


def prepare(data, work):
    """Load data; also the pool initializer, because macOS starts workers without our globals."""
    global DATA, WORK
    DATA, WORK = data, work
    likelihood.load_planck(data / next(iter(likelihood.SOURCES)))
    likelihood.load_supernovae(data)


def evaluate(job):
    p, model = job
    try:
        vector, derived = exact(p, model)
        return np.concatenate([vector[b] for b in BLOCKS]), derived, np.array([len(vector[b]) for b in BLOCKS])
    except Exception as error:  # noqa: BLE001 - outside the allowed background region
        return str(error)[:200]


def full_point(q, model, delta0):
    p = np.empty(10)
    p[:7], p[7], p[8], p[9] = q[:7], 0.0, 0.0, delta0
    if model != "lcdm":
        p[7:9] = q[7:9]
    return p


def run_exact(points, model, delta0, workers):
    with Pool(workers, prepare, (DATA, WORK)) as pool:
        out = pool.map(evaluate, [(full_point(q, model, delta0), model) for q in points], chunksize=2)
    good = np.array([not isinstance(o, str) for o in out])
    if not good.any():
        raise RuntimeError(out[0])
    return good, np.array([o[0] for o in out if not isinstance(o, str)]), np.array([o[1] for o in out if not isinstance(o, str)]), \
        next(o[2] for o in out if not isinstance(o, str)), [o for o in out if isinstance(o, str)]


def features(q):
    """Cubic in all coordinates; higher order in c_de and x_s."""
    q = np.atleast_2d(q)
    u = (q[:, :7] - CENTRE) / (3 * WIDTH)
    columns = [u]
    if q.shape[1] > 7:
        columns.append(np.column_stack([2 * q[:, 7] / BOX["c_de"][1] - 1, 2 * q[:, 8] / (1 + q[:, 8]) - 1]))
    u = np.hstack(columns)
    dark = set(range(7, u.shape[1]))
    out = [np.ones(len(u))]
    for order in range(1, 8 if dark else 4):
        for combo in itertools.combinations_with_replacement(range(u.shape[1]), order):
            ordinary = sum(i not in dark for i in combo)
            if order <= 3 or (ordinary == 0) or (ordinary == 1 and order <= 5):
                out.append(np.prod(u[:, combo], axis=1))
    return np.column_stack(out)


class Emulator:
    def __init__(self, points, vectors, derived, sizes, weights=None):
        X = features(points)
        root = np.ones(len(X)) if weights is None else np.sqrt(weights)
        scale = np.sqrt(np.mean((X * root[:, None]) ** 2, axis=0))
        A = np.vstack([X * root[:, None] / scale, 1e-5 * math.sqrt(len(X)) * np.eye(X.shape[1])])
        B = np.vstack([vectors * root[:, None], np.zeros((X.shape[1], vectors.shape[1]))])
        coefficients = np.linalg.lstsq(A, B, rcond=None)[0] / scale[:, None]
        D = np.vstack([derived * root[:, None], np.zeros((X.shape[1], derived.shape[1]))])
        self.derived_coefficients = np.linalg.lstsq(A, D, rcond=None)[0] / scale[:, None]
        edges = np.concatenate([[0], np.cumsum(sizes)])
        self.forms = {b: coefficients[:, edges[i]:edges[i + 1]] @ coefficients[:, edges[i]:edges[i + 1]].T
                      for i, b in enumerate(BLOCKS)}

    def form(self, data):
        return sum(self.forms[b] for b in used_blocks(data))

    def derived(self, q):
        return features(q) @ self.derived_coefficients


def used_blocks(data):
    extra = data.replace("planck_desi", "").strip("_")
    return list(BLOCKS[:5]) + ([extra] if extra else [])


def block_chi2(vectors, sizes, data):
    edges = np.concatenate([[0], np.cumsum(sizes)])
    return sum(np.sum(vectors[:, edges[i]:edges[i + 1]] ** 2, axis=1) for i, b in enumerate(BLOCKS) if b in used_blocks(data))


def inside(q):
    if q.shape[1] == 7:
        return np.ones(len(q), bool)
    (c0, c1), (s0, s1) = BOX["c_de"], BOX["x_s_over_x0"]
    return (q[:, 7] > c0) & (q[:, 7] < c1) & (q[:, 8] > s0) & (q[:, 8] < s1)


def chains(chi2, dimension, rng, temperature=1.0, walkers=200, steps=12000, ladder=(1.0, 1.8, 3.2, 6.0, 12.0),
           start=((0.2, 2.0), (0.1, 3.0))):
    """Differential-evolution Metropolis with parallel tempering; returns the coldest ensemble.

    Tempering is needed: a narrow neck joins the strongly screened region to a LCDM-like one.
    start gives the uniform starting ranges of c_de and x_s/x_0.
    """
    ladder = temperature * np.array(ladder[:3] if dimension == 7 else ladder)
    q = np.empty((len(ladder), walkers, dimension))
    q[..., :7] = CENTRE + 0.5 * WIDTH * rng.normal(size=(len(ladder), walkers, 7))
    if dimension > 7:
        q[..., 7] = rng.uniform(*start[0], q.shape[:2])
        q[..., 8] = rng.uniform(*start[1], q.shape[:2])
    value = chi2(q.reshape(-1, dimension)).reshape(q.shape[:2])
    kept, half, levels = [], walkers // 2, np.arange(len(ladder))[:, None]
    for step in range(steps):
        first = np.arange(half)
        for group, other in ((first, first + half), (first + half, first)):
            i, j = rng.integers(0, half, (2, len(ladder), half))
            gamma = 1.0 if step % 10 == 0 else 2.38 / math.sqrt(2 * dimension) * rng.choice([0.3, 1.0])
            old = q[:, group]
            new = old + gamma * (q[levels, other[i]] - q[levels, other[j]]) + 1e-5 * rng.normal(size=old.shape) * np.ptp(q, axis=1)[:, None]
            good = inside(new.reshape(-1, dimension)).reshape(new.shape[:2])
            c = chi2(np.where(good[..., None], new, old).reshape(-1, dimension)).reshape(good.shape)
            accept = good & (np.log(rng.random(good.shape)) < (value[:, group] - c) / (2 * ladder[:, None]))
            q[:, group] = np.where(accept[..., None], new, old)
            value[:, group] = np.where(accept, c, value[:, group])
        for t in range(step % 2, len(ladder) - 1, 2):
            partner = rng.permutation(walkers)
            gain = (value[t] - value[t + 1, partner]) * (1 / ladder[t] - 1 / ladder[t + 1]) / 2
            swap = np.log(rng.random(walkers)) < gain
            a, b = np.flatnonzero(swap), partner[swap]
            q[t, a], q[t + 1, b] = q[t + 1, b].copy(), q[t, a].copy()
            value[t, a], value[t + 1, b] = value[t + 1, b].copy(), value[t, a].copy()
        if step >= steps // 3 and step % 10 == 0:
            kept.append(q[0].copy())
    return np.array(kept)


def emulated_chi2(emulator, data):
    G = emulator.form(data)

    def chi2(q):
        X = features(q)
        return np.einsum("ij,ij->i", X @ G, X)
    return chi2


def r_hat(samples):
    """Split Gelman-Rubin over the walkers, samples[step, walker, parameter]."""
    n = len(samples) // 2
    parts = np.concatenate([samples[:n], samples[n:2 * n]], axis=1)
    within = parts.var(axis=0, ddof=1).mean(axis=0)
    between = parts.mean(axis=0).var(axis=0, ddof=1)
    return np.sqrt((n - 1) / n + between / within)


def stored(path):
    return dict(np.load(path)) if path.exists() else None


def sample(model, delta0, workers, rounds, count, rng, label):
    """Training points: a wide first round, then tempered posteriors of all data sets."""
    path = WORK / f"train_{label}.npz"
    dimension = MODELS[model]
    have = stored(path)
    done = 0 if have is None else int(have["rounds"])
    for r in range(done, rounds):
        if r == 0:
            points = np.empty((count, dimension))
            points[:, :7] = CENTRE + 2.0 * WIDTH * rng.normal(size=(count, 7))
            if dimension > 7:
                points[:, 7] = rng.uniform(*BOX["c_de"], count)
                u = rng.uniform(0, BOX["x_s_over_x0"][1] / (1 + BOX["x_s_over_x0"][1]), count)
                points[:, 8] = u / (1 - u)
        else:
            emulator = Emulator(have["points"], have["vectors"], have["derived"], have["sizes"])
            points = []
            for data in likelihood.COMBINATIONS:
                kept = chains(emulated_chi2(emulator, data), dimension, rng, temperature=4.0 if r == 1 else 2.5, steps=1500)
                kept = kept.reshape(-1, dimension)
                points.append(kept[rng.choice(len(kept), count // 5, replace=False)])
            points = np.vstack(points)
        good, vectors, derived, sizes, errors = run_exact(points, model, delta0, workers)
        print(label, "round", r, "exact points", good.sum(), "rejected", len(errors), errors[:1], flush=True)
        new = {"points": points[good], "vectors": vectors, "derived": derived}
        if have is not None:
            emulator = Emulator(have["points"], have["vectors"], have["derived"], have["sizes"])
            for data in likelihood.COMBINATIONS:
                error = emulated_chi2(emulator, data)(new["points"]) - block_chi2(vectors, sizes, data)
                print("   emulator error before retraining", data, np.percentile(error, [5, 50, 95]).round(3), flush=True)
            new = {k: np.concatenate([have[k], new[k]]) for k in new}
        have = {**new, "sizes": sizes, "rounds": r + 1}
        np.savez(path, **have)
    return have


def weighted(values, weights):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order]) / weights.sum()
    q = np.interp([0.025, 0.16, 0.5, 0.84, 0.975], cumulative, values[order])
    mean = np.average(values, weights=weights)
    return {"mean": float(mean), "sd": float(np.sqrt(np.average((values - mean) ** 2, weights=weights))),
            "q025": q[0], "q16": q[1], "median": q[2], "q84": q[3], "q975": q[4]}


def posterior(model, delta0, have, data, workers, count, rng, label):
    dimension = MODELS[model]
    emulator = Emulator(have["points"], have["vectors"], have["derived"], have["sizes"])
    chi2 = emulated_chi2(emulator, data)
    kept = chains(chi2, dimension, rng)
    hat = r_hat(kept)
    flat = kept.reshape(-1, dimension)
    chosen = flat[rng.choice(len(flat), count, replace=False)]
    start = flat[np.argmin(chi2(flat))]
    scale = flat.std(axis=0)
    best = minimize(lambda u: float(chi2((start + u * scale)[None])[0]) if inside((start + u * scale)[None])[0] else 1e9,
                    np.zeros(dimension), method="Powell", options={"xtol": 1e-4, "ftol": 1e-10, "maxiter": 20000})
    chosen = np.vstack([start + best.x * scale, chosen])
    good, vectors, derived, sizes, errors = run_exact(chosen, model, delta0, workers)
    if not good[0]:
        raise RuntimeError("best point failed")
    chosen = chosen[good]
    value = block_chi2(vectors, sizes, data)
    difference = value - chi2(chosen)
    best_index = int(np.argmin(value))
    blocks = {b: float(block) for b, block in zip(
        used_blocks(data), [np.sum(part[best_index] ** 2) for part, b in
                            zip(np.split(vectors, np.cumsum(sizes)[:-1], axis=1), BLOCKS) if b in used_blocks(data)])}
    log_weight = -0.5 * difference[1:]
    weights = np.exp(log_weight - log_weight.max())
    table = {n: weighted(chosen[1:, i], weights) for i, n in enumerate(NAMES[:dimension])}
    table.update({n: weighted(derived[1:, i], weights) for i, n in enumerate(("h", "Omega_m", "sigma8"))})
    amplitude = chosen[1:, 4] * np.exp(2 * chosen[1:, 5])
    table["A_s_1e9"] = weighted(amplitude, weights)
    result = {"model": model, "delta0": None if model == "lcdm" else delta0, "data": data,
              "chi2_min": float(value[best_index]), "chi2_parts": blocks,
              "best": {**{n: float(v) for n, v in zip(NAMES, chosen[best_index])},
                       **{n: float(v) for n, v in zip(("h", "Omega_m", "sigma8"), derived[best_index])}},
              "posterior": table, "r_hat_max": float(hat.max()), "box": None if model == "lcdm" else BOX, "exact_points": int(good.sum()) - 1, "rejected": len(errors),
              "effective_samples": float(weights.sum() ** 2 / (weights**2).sum()),
              "emulator_error_5_50_95": np.percentile(difference[1:], [5, 50, 95]).tolist()}
    np.savez(WORK / f"posterior_{label}_{data}.npz", points=chosen, derived=derived, chi2=value, weights=np.concatenate([[0.0], weights]))
    print(label, data, "chi2", round(result["chi2_min"], 2), "R", round(result["r_hat_max"], 4), "ESS",
          round(result["effective_samples"]), "emulator", np.round(result["emulator_error_5_50_95"], 3),
          {n: (round(table[n]["mean"], 4), round(table[n]["sd"], 4)) for n in ("h", "Omega_m", "sigma8", *NAMES[7:dimension])}, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="data directory of fit_v8.py")
    parser.add_argument("--work", type=Path, required=True, help="directory for training points and samples")
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--delta0", type=float, default=1.0)
    parser.add_argument("--c-de-max", type=float, default=BOX["c_de"][1], help="3.4 was used for delta0=0.3")
    parser.add_argument("--x-s-max", type=float, default=BOX["x_s_over_x0"][1], help="10 was used for delta0=0.3")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--count", type=int, default=1500)
    parser.add_argument("--importance", type=int, default=600)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    BOX.update({"c_de": (0.0, args.c_de_max), "x_s_over_x0": (0.0, args.x_s_max)})
    args.work.mkdir(parents=True, exist_ok=True)
    prepare(args.data.resolve(), args.work.resolve())
    rng = np.random.default_rng(20260901)
    label = args.model + ("" if args.model == "lcdm" else f"_{args.delta0:g}")
    have = sample(args.model, args.delta0, args.workers, args.rounds, args.count, rng, label)
    results = [posterior(args.model, args.delta0, have, d, args.workers, args.importance, rng, label) for d in likelihood.COMBINATIONS]
    args.output.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
