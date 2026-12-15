#!/usr/bin/env python3
"""Convergence and significance checks for the V9 posteriors, outside CI.

Uses only the training points written by mcmc_v9.py in --work; no CLASS calls.

ensembles  Four independent tempered ensembles per data set and delta0: two start like
           mcmc_v9.py, one at small and one at large x_s. Reported: medians of c_de and
           x_s/x_0 per ensemble and the Gelman-Rubin ratio between ensembles.
toys       Distribution of T = chi2_LCDM - min chi2_screening when LCDM is true. LCDM is
           the corner c_de = x_s = 0 of the prior box: the extra parameters sit on its
           boundary, so Wilks' theorem does not give this distribution. Simulated data
           are the emulated LCDM best fit plus unit Gaussian noise in the whitened
           residual space. The seven other parameters are profiled linearly around the
           real-data profile on a (c_de, x_s) grid. The maximum over both delta0 values
           is also recorded, because delta0 was chosen after the data were seen.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2_dist
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import mcmc_v9 as m  # noqa: E402

CASES = {1.0: ("strong_screening_1", (2.4, 7.0)), 0.3: ("strong_screening_0.3", (3.4, 10.0))}
DATA_SETS = ("planck_desi", "planck_desi_pantheonplus", "planck_desi_union3", "planck_desi_desy5", "planck_desi_dovekie")
RECORD = HERE.parent / "data" / "v9_class_posteriors.json"
OUTPUT = HERE.parent / "data" / "v9_significance.json"
WORK = Path(".")


def exponents(dimension: int) -> np.ndarray:
    """Monomials of mcmc_v9.features as an exponent matrix, in the same order."""
    dark = set(range(7, dimension))
    rows = [np.zeros(dimension, int)]
    for order in range(1, 8 if dark else 4):
        for combo in itertools.combinations_with_replacement(range(dimension), order):
            ordinary = sum(i not in dark for i in combo)
            if order <= 3 or ordinary == 0 or (ordinary == 1 and order <= 5):
                row = np.zeros(dimension, int)
                np.add.at(row, list(combo), 1)
                rows.append(row)
    return np.array(rows)


POWERS = exponents(9)


def features(q):
    """mcmc_v9.features without the Python loop over monomials."""
    q = np.atleast_2d(q)
    u = np.column_stack([(q[:, :7] - m.CENTRE) / (3 * m.WIDTH), 2 * q[:, 7] / m.BOX["c_de"][1] - 1, 2 * q[:, 8] / (1 + q[:, 8]) - 1])
    table = u[:, :, None] ** np.arange(POWERS.max() + 1)
    return np.prod(table[:, np.arange(9), POWERS], axis=2)


def set_box(delta0: float) -> None:
    box = CASES[delta0][1]
    m.BOX.update({"c_de": (0.0, box[0]), "x_s_over_x0": (0.0, box[1])})


def setup(delta0: float):
    """Emulator coefficients of the whitened residual vector; same fit as mcmc_v9.Emulator."""
    set_box(delta0)
    z = dict(np.load(WORK / f"train_{CASES[delta0][0]}.npz"))
    X = features(z["points"])
    scale = np.sqrt(np.mean(X**2, axis=0))
    A = np.vstack([X / scale, 1e-5 * math.sqrt(len(X)) * np.eye(X.shape[1])])
    B = np.vstack([z["vectors"], np.zeros((X.shape[1], z["vectors"].shape[1]))])
    return np.linalg.lstsq(A, B, rcond=None)[0] / scale[:, None], z["sizes"]


def columns(sizes, data):
    edges = np.concatenate([[0], np.cumsum(sizes)])
    return np.concatenate([np.arange(edges[i], edges[i + 1]) for i, b in enumerate(m.BLOCKS) if b in m.used_blocks(data)])


def ensembles(job):
    delta0, data, seed = job
    C, sizes = setup(delta0)
    C = C[:, columns(sizes, data)]
    G = C @ C.T

    def chi2(q):
        X = features(q)
        return np.einsum("ij,ij->i", X @ G, X)

    box = CASES[delta0][1]
    starts = {"default_a": ((0.2, 2.0), (0.1, 3.0)), "default_b": ((0.2, 2.0), (0.1, 3.0)),
              "small_x_s": ((0.05, 0.6), (0.01, 0.3)), "large_x_s": ((1.2, 0.95 * box[0]), (3.0, 0.9 * box[1]))}
    out, means, variances = {}, [], []
    for i, (name, start) in enumerate(starts.items()):
        kept = m.chains(chi2, 9, np.random.default_rng([seed, i]), start=start)
        flat = kept.reshape(-1, 9)
        means.append(flat.mean(axis=0))
        variances.append(flat.var(axis=0))
        out[name] = {"median_c_de": float(np.median(flat[:, 7])), "median_x_s_over_x0": float(np.median(flat[:, 8])),
                     "q16_q84_x_s_over_x0": np.quantile(flat[:, 8], [0.16, 0.84]).tolist(),
                     "r_hat_within": float(m.r_hat(kept).max()), "chi2_min_emulated": float(chi2(flat).min())}
    n = len(flat)
    within, between = np.mean(variances, axis=0), np.var(means, axis=0, ddof=1)
    r_hat = np.sqrt((n - 1) / n + between / within)
    print(delta0, data, "R between ensembles", round(float(r_hat.max()), 5), flush=True)
    return {"delta0": delta0, "data": data, "ensembles": out, "r_hat_between_max": float(r_hat.max()),
            "r_hat_between_c_de_x_s": r_hat[7:].tolist()}


def profile_grid(delta0, C, basis, n_c, n_s):
    """Profiled residuals on a (c_de, x_s) grid, uniform in the emulator coordinates.

    Residuals and Jacobian columns lie in the row space of C, so they are stored in the
    coordinates of `basis`, an orthonormal basis of that space.
    """
    set_box(delta0)
    box = CASES[delta0][1]

    def residual(q):
        return features(q)[0] @ C

    def point(u, c, s):
        return np.r_[m.CENTRE + u * m.WIDTH, c, s]

    top = 2 * box[1] / (1 + box[1]) - 1
    grid = [(c, (1 + v) / (1 - v)) for c in np.linspace(0, box[0], n_c) for v in np.linspace(-1, top, n_s)]
    steps = np.zeros((7, 9))
    steps[np.arange(7), np.arange(7)] = 0.05 * m.WIDTH
    values, shifts, bases, row_start = [], [], [], np.zeros(7)
    guess = row_start
    for k, (c, s) in enumerate(grid):
        if k % n_s == 0:
            guess = row_start
        fit = least_squares(lambda u: residual(point(u, c, s)), guess, method="lm", xtol=1e-10, ftol=1e-12)
        guess = fit.x
        if k % n_s == 0:
            row_start = fit.x
        q = point(fit.x, c, s)
        r = residual(q)
        J = np.column_stack([(residual(q + e) - residual(q - e)) / 0.1 for e in steps])
        values.append(float(r @ r))
        shifts.append(basis @ r)
        bases.append(np.linalg.qr(J)[0].T @ basis.T)
    return {"grid": np.array(grid), "chi2": np.array(values), "residuals": np.array(shifts), "bases": np.array(bases)}


def toy_statistics(profiles, toys, rng, batch=1000):
    """T for each delta0 and their maximum, all from the same simulated data.

    Only the noise along the basis matters: its square norm cancels in T.
    """
    reduced = []
    for p in profiles:
        b = p["residuals"] - p["residuals"][0]
        Q = p["bases"]
        Qb = np.einsum("gkr,gr->gk", Q, b)
        reduced.append((b, Q.reshape(-1, Q.shape[2]), Qb, np.sum(b * b, axis=1) - np.sum(Qb * Qb, axis=1)))
    dimension = reduced[0][0].shape[1]
    out = [[] for _ in profiles]
    for start in range(0, toys, batch):
        z = rng.standard_normal((dimension, min(batch, toys - start)))
        for i, (b, Q, Qb, constant) in enumerate(reduced):
            projected = (Q @ z).reshape(len(b), -1, z.shape[1]) + Qb[:, :, None]
            value = constant[:, None] + 2 * (b @ z) - np.sum(projected**2, axis=1) + np.sum(Qb**2, axis=1)[:, None]
            out[i].append(value[0] - value.min(axis=0))
    return [np.concatenate(o) for o in out]


def summary(T, observed):
    p = (np.count_nonzero(T >= observed) + 1) / (len(T) + 1)
    nominal = float(chi2_dist.sf(observed, 2))
    return {"delta_chi2_exact": -observed, "p_toys": float(p), "sigma_toys": float(norm.isf(p / 2)),
            "p_chi2_2dof": nominal, "sigma_chi2_2dof": float(norm.isf(nominal / 2)),
            "toy_quantiles_50_90_99_999": np.quantile(T, [0.5, 0.9, 0.99, 0.999]).tolist(),
            "toy_mean": float(T.mean()), "toy_fraction_below_1e-6": float(np.mean(T < 1e-6))}


def significance(job):
    data, toys, seed, grid = job
    record = json.loads(RECORD.read_text())["posteriors"]
    chi2_min = {(r["delta0"], r["data"]): r["chi2_min"] for r in record}
    coefficients = {}
    for d in CASES:
        C, sizes = setup(d)
        coefficients[d] = C[:, columns(sizes, data)]
    span = np.linalg.svd(np.vstack(list(coefficients.values())), full_matrices=False)
    basis = span[2][span[1] > 1e-12 * span[1][0]]
    rank = len(basis)
    profiles = [profile_grid(d, coefficients[d], basis, grid, grid) for d in CASES]
    T = toy_statistics(profiles, toys, np.random.default_rng(seed))
    rows = {}
    observed = {}
    for d, p, t in zip(CASES, profiles, T):
        observed[d] = chi2_min[(None, data)] - chi2_min[(d, data)]
        best = int(np.argmin(p["chi2"]))
        rows[f"delta0={d:g}"] = {**summary(t, observed[d]), "T_emulated_grid": float(p["chi2"][0] - p["chi2"][best]),
                                 "chi2_LCDM_corner_emulated": float(p["chi2"][0]), "chi2_LCDM_exact": chi2_min[(None, data)],
                                 "grid_best_c_de_x_s": p["grid"][best].tolist()}
    rows["max_over_delta0"] = summary(np.maximum(*T), max(observed.values()))
    print(data, {k: (round(v["delta_chi2_exact"], 2), round(v["sigma_toys"], 2), round(v["sigma_chi2_2dof"], 2)) for k, v in rows.items()},
          flush=True)
    return {"data": data, "noise_dimension": rank, **rows}


def main():
    global WORK
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, required=True, help="work directory of mcmc_v9.py with train_*.npz")
    parser.add_argument("--toys", type=int, default=400000)
    parser.add_argument("--grid", type=int, default=61, help="points per axis; 31 lowers the toy 99%% quantile by about 0.1")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    WORK = args.work.resolve()
    test = np.random.default_rng(1).uniform([*m.CENTRE - m.WIDTH, 0.0, 0.0], [*m.CENTRE + m.WIDTH, 2.0, 5.0], (50, 9))
    if not np.allclose(features(test), m.features(test), rtol=1e-12, atol=1e-12):
        raise RuntimeError("fast features differ from mcmc_v9.features")
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(WORK,)) as pool:
        toys = [pool.submit(significance, (d, args.toys, 20261215 + i, args.grid)) for i, d in enumerate(DATA_SETS)]
        runs = [pool.submit(ensembles, (d0, d, 7000 + 10 * i + j)) for i, d0 in enumerate(CASES) for j, d in enumerate(DATA_SETS)]
        toys, runs = [f.result() for f in toys], [f.result() for f in runs]
    result = {
        "note": ("Emulator-only checks of the V9 record. Toys: LCDM best fit plus unit Gaussian noise in the whitened "
                 f"residual space; nuisance parameters profiled linearly on a {args.grid} x {args.grid} grid in (c_de, x_s); "
                 "observed values are the exact CLASS minima; two-sided sigma. Ensembles: four independent tempered runs "
                 "per case, two started at the ends of the x_s range."),
        "toys": args.toys, "grid": [args.grid, args.grid], "significance": toys, "ensembles": runs,
    }
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print("wrote", args.output)


def _init(work):
    global WORK
    WORK = work


if __name__ == "__main__":
    main()
