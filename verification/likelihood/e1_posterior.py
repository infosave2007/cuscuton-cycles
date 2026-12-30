#!/usr/bin/env python3
"""Weak E1_1 V9 posterior: Metropolis proposals followed by direct CLASS weights.

The five data combinations share forward evaluations, never a product of SN
likelihoods. Only independent importance draws enter the final quantiles.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path

if __package__:
    from . import e1_fit as engine
    from . import e1_prior as calibration
    from .e1_diagnostics import diagnostics
else:
    import e1_fit as engine
    import e1_prior as calibration
    from e1_diagnostics import diagnostics

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from cuscuton_common import require

v9, fit = engine.v9, engine.fit
DIM = len(engine.NAMES)
CHAIN_COUNT, STEPS, WARMUP = 4, 10000, 2000
CUT_RETENTION = 0.25  # keep this fraction of g>1 controls; undo in the weights
LEFT, RIGHT = np.triu_indices(DIM)


def amplitude(q):
    return q[..., 4] * np.exp(2 * q[..., 5])


def allowed(q):
    return calibration.allowed(q[..., 3], amplitude(q))


def features(z):
    """Second-order model for whitened residuals (not for chi-square)."""
    z = np.atleast_2d(z)
    return np.column_stack([np.ones(len(z)), z, z[:, LEFT] * z[:, RIGHT]])


def limits(start):
    # Flat in the seven V9 coordinates, in a broad box. Never extrapolate g.
    lower, upper = start - 7 * v9.WIDTH, start + 7 * v9.WIDTH
    lower[3], upper[3] = max(lower[3], calibration.NS_MIN), min(upper[3], calibration.NS_MAX)
    return (lower - start) / v9.WIDTH, (upper - start) / v9.WIDTH


def residual_models(points, vectors, sizes):
    start = points[0]
    X = features((points - start) / v9.WIDTH)
    coeff, _, rank, _ = np.linalg.lstsq(X, vectors, rcond=None)
    require(rank == X.shape[1], "Incomplete training design")
    blocks = dict(zip(v9.BLOCKS, np.split(coeff, np.cumsum(sizes)[:-1], axis=1)))
    # QR preserves the norm and avoids projecting thousands of SN residuals
    # at each proposal. One sample of SN distances per combination.
    return {name: np.linalg.qr(np.hstack([blocks[b] for b in v9.used_blocks(name)]).T, mode="r").T
            for name in fit.COMBINATIONS}


def score(z, model):
    residual = features(z) @ model
    return np.einsum("ij,ij->i", residual, residual)


def profile(start, model):
    """Unrestricted proposal and constrained mode, both rechecked by CLASS."""
    lo, hi = limits(start)
    result = least_squares(lambda z: (features(z) @ model)[0], np.zeros(DIM), bounds=(lo, hi))
    require(result.success, "Unconstrained proposal failed")
    mode = result.x
    covariance = np.linalg.inv(result.jac.T @ result.jac)
    if allowed(start + mode * v9.WIDTH):
        return mode, covariance, mode

    def feasible(z):
        q = start + z * v9.WIDTH
        return 1 - 1e-7 - float(calibration.g(q[3], amplitude(q)))

    sol = minimize(lambda z: score(z, model)[0], mode, method="SLSQP", bounds=list(zip(lo, hi)),
                   constraints={"type": "ineq", "fun": feasible}, options={"ftol": 1e-9, "maxiter": 500})
    require(sol.success and allowed(start + sol.x * v9.WIDTH), f"Constrained profile failed: {sol.message}")
    return mode, covariance, sol.x


def simulate(start, model, mode, covariance, rng):
    """Independence Metropolis, with Gaussian proposal and exact proposal ratio.

    These chains explore the surrogate only. No adaptation or tempering in
    retained draws. Start from four dispersed, feasible states.
    """
    lo, hi = limits(start)
    proposal = multivariate_normal(mode, 1.15**2 * covariance)
    n = WARMUP + STEPS
    z = proposal.rvs(size=(n, CHAIN_COUNT), random_state=rng).reshape(-1, DIM)
    valid = ((z >= lo) & (z <= hi)).all(axis=1) & allowed(start + z * v9.WIDTH)
    ratios = np.full(len(z), -np.inf)
    ratios[valid] = -0.5 * score(z[valid], model) - proposal.logpdf(z[valid])
    ratios = ratios.reshape(n, CHAIN_COUNT)
    z = z.reshape(n, CHAIN_COUNT, DIM)
    trial = rng.multivariate_normal(mode, 2.25 * covariance, 1000)
    good = ((trial >= lo) & (trial <= hi)).all(axis=1) & allowed(start + trial * v9.WIDTH)
    current = trial[good][:CHAIN_COUNT]
    require(len(current) == CHAIN_COUNT, "No feasible dispersed starts")
    logw = -0.5 * score(current, model) - proposal.logpdf(current)
    logu = np.log(rng.random((n, CHAIN_COUNT)))
    accepted = 0
    for i in range(n):
        take = logu[i] < ratios[i] - logw
        current[take] = z[i, take]
        logw[take] = ratios[i, take]
        z[i] = current
        if i >= WARMUP:
            accepted += take.sum()
    draws = z[WARMUP:].transpose(1, 0, 2)
    stats = diagnostics(draws)
    stats["acceptance"] = float(accepted / (CHAIN_COUNT * STEPS))
    return draws, stats


def shared_proposals(start, models, work):
    """Mixture of overdispersed local and conditional Gaussians for all five fits."""
    components, optima, diagnostics_by_data = [], [], {}
    for i, (name, model) in enumerate(models.items()):
        mode, cov, constrained = profile(start, model)
        optima.extend((mode, constrained))
        draws, stats = simulate(start, model, mode, cov, np.random.default_rng(engine.SEED + i + 1))
        diagnostics_by_data[name] = stats
        np.savez(work / f"chains_{name}.npz", points=start + draws * v9.WIDTH)
        flat = draws.reshape(-1, DIM)
        components.append(multivariate_normal(mode, 1.06**2 * cov))
        components.append(multivariate_normal(flat.mean(axis=0), 1.12**2 * np.cov(flat.T)))
        print(name, "Rhat", round(stats["r_hat_max"], 4), "bulk/tail ESS",
              round(stats["bulk_ess_min"]), round(stats["tail_ess_min"]), flush=True)
    return components, start + np.array(optima) * v9.WIDTH, diagnostics_by_data


def importance_draws(start, components, count):
    """IID draws from one known mixture, thinned outside the g prior.

    Evaluate the *whole* proposal density, not the likelihood for whichever
    data set supplied a component. Common normalizations cancel. Fixed batch
    size makes the first draws reproducible when increasing count.
    """
    rng = np.random.default_rng(engine.SEED + 100)
    lo, hi = limits(start)
    chunks = []
    while sum(map(len, chunks)) < count:
        which = rng.integers(len(components), size=512)
        z = np.empty((len(which), DIM))
        for i, component in enumerate(components):
            chosen = which == i
            z[chosen] = component.rvs(size=int(chosen.sum()), random_state=rng)
        inside = ((z >= lo) & (z <= hi)).all(axis=1)
        keep = allowed(start + z * v9.WIDTH) | (rng.random(len(z)) < CUT_RETENTION)
        chunks.append(z[inside & keep])
        require(len(chunks) < 100 + count, "No proposal mass in the prior box")
    z = np.vstack(chunks)[:count]
    points = start + z * v9.WIDTH
    lp = logsumexp([dist.logpdf(z) for dist in components], axis=0) - np.log(len(components))
    lp += np.where(allowed(points), 0.0, np.log(CUT_RETENTION))
    return points, lp


def forward(data, work, workers, count):
    training, vectors, _, sizes = engine.train(data, work, workers)
    models = residual_models(training, vectors, sizes)
    components, optima, stats = shared_proposals(training[0], models, work)
    draws, lp = importance_draws(training[0], components, count)
    case = engine.inputs()
    tag = engine.cache_tag(data, case)
    with get_context("spawn").Pool(workers, initializer=engine.prepare, initargs=(data, case)) as pool:
        modes = engine.evaluate(pool, work / "profiles.npz", optima, tag)
        results = engine.evaluate(pool, work / "importance.npz", draws, tag)
    return training[0], models, stats, optima, modes, draws, lp, results


def blocks(result):
    vectors, aux, sizes = result
    parts = np.split(vectors, np.cumsum(sizes)[:-1], axis=1)
    return np.column_stack([np.sum(part**2, axis=1) for part in parts]), aux


def compact(start, models, optima, modes, draws, lp, results):
    """Retain enough to recompute intervals without CLASS or the training data."""
    scores, derived = blocks(results)
    profiles, prof_derived = blocks(modes)
    z = (draws - start) / v9.WIDTH
    return dict(points=draws, log_proposal=lp, blocks=scores, derived=derived,
                profile_points=optima, profile_blocks=profiles, profile_derived=prof_derived,
                surrogate_chi2=np.column_stack([score(z, models[d]) for d in fit.COMBINATIONS]))


def weights(chi, lp, mask):
    """Self-normalized importance weights; proposal is the actual shared mixture."""
    require(mask.any(), "No feasible importance samples")
    log_weight = np.where(mask, -0.5 * chi - lp, -np.inf)
    total = logsumexp(log_weight)
    require(np.isfinite(total), "No finite likelihood")
    return np.exp(log_weight - total)


def values(q, derived):
    power = amplitude(q)
    g, delta = calibration.evaluate(q[:, 3], power)
    h, omega, sigma8, d2 = derived.T
    return {**dict(zip(engine.NAMES, q.T)), "H0": h * 100, "Omega_m": omega, "sigma8": sigma8,
            "S8": sigma8 * np.sqrt(omega / 0.3), "D2": d2, "A_gamma_1e9": power, "g": g, "delta": delta}


def summarize(data, i, samples, stats):
    ids = [v9.BLOCKS.index(b) for b in v9.used_blocks(data)]
    q = samples["points"]
    chi = samples["blocks"][:, ids].sum(axis=1)
    mask = allowed(q)
    lp = samples["log_proposal"]
    w0 = weights(chi, lp, np.ones(len(q), dtype=bool))
    w = weights(chi, lp, mask)
    table = {}
    for name, x in values(q, samples["derived"]).items():
        # Exclude zero weights from the interpolation at hard prior boundaries.
        entry = v9.weighted(x[mask], w[mask])
        entry["mean_mcse"] = float(np.linalg.norm(w * (x - entry["mean"])))
        table[name] = entry
    # Search points and estimates of the optimum must not enter the posterior.
    solved = np.vstack([samples["profile_points"], q])
    parts = np.vstack([samples["profile_blocks"], samples["blocks"]])
    aux = np.vstack([samples["profile_derived"], samples["derived"]])
    scores = parts[:, ids].sum(axis=1)
    k = int(np.argmin(np.where(allowed(solved), scores, np.inf)))
    best = {n: float(x[k]) for n, x in values(solved, aux).items()}
    ess = float(1 / (w @ w))
    ok = (stats["r_hat_max"] < 1.01 and min(stats["tail_ess_min"], stats["bulk_ess_min"]) >= 400
          and ess > 100 and max(w) < 0.05)
    return {"data": data, "diagnostics_ok": bool(ok), "diagnostics": stats,
            "n_valid": int(mask.sum()), "effective_samples": ess, "max_weight": float(max(w)),
            "uncut_ess": float(1 / (w0 @ w0)), "uncut_probability_allowed": float(w0[mask].sum()),
            "surrogate_minus_class_5_50_95": np.percentile(samples["surrogate_chi2"][:, i] - chi, [5, 50, 95]).tolist(),
            "posterior": table, "chi2_best_evaluated": float(scores[k]),
            "chi2_parts": {v9.BLOCKS[j]: float(parts[k, j]) for j in ids}, "best": best,
            "uncut_best_evaluated": float(min(scores)), "constrained_profile_chi2": float(scores[2*i + 1])}


def compute(data, work, workers, count, samples_path):
    require(count >= 128 and workers >= 1, "Need at least 128 importance draws and one worker")
    start, models, stats, optima, modes, draws, lp, results = forward(data, work, workers, count)
    samples = compact(start, models, optima, modes, draws, lp, results)
    rows = [summarize(name, i, samples, stats[name]) for i, name in enumerate(fit.COMBINATIONS)]
    for row in rows:
        print(row["data"], "chi2", round(row["chi2_best_evaluated"], 3), "ESS",
              round(row["effective_samples"]), "diagnostics", row["diagnostics_ok"], flush=True)
    lo, hi = limits(start)
    np.savez_compressed(samples_path, **samples)
    return {"method": "E1_1 weak V9, 4 coherent CLASS modes, frozen-field modulation, power law. "
                      "Metropolis on a surrogate, independent shared importance samples with full CLASS weights.",
            "fixed": {"c_de": engine.FIXED[0], "x_s_over_x0": engine.FIXED[1], "delta0": engine.FIXED[2],
                      "mnu_eV": fit.M_NU, "delta_N_eff": engine.inputs()["point"]["delta_N_eff_total"],
                      "phi_freeze": engine.inputs()["point"]["phi_freeze"], "u_per_ad": engine.inputs()["u"]},
            "data_sha256": {k: v[1] for k, v in fit.SOURCES.items()},
            "calibration_sha256": hashlib.sha256(calibration.OUTPUT.read_bytes()).hexdigest(),
            "samples_sha256": hashlib.sha256(samples_path.read_bytes()).hexdigest(),
            "seed": engine.SEED, "training": engine.TRAIN, "chains": CHAIN_COUNT, "steps": STEPS, "warmup": WARMUP,
            "shared_draws": count, "outside_cut_retention": CUT_RETENTION,
            "prior": "Uniform in V9 coordinates within bounds, g<=1 and 0<=delta<=0.03. Tau and calibration penalties once.",
            "bounds": {k: [a, b] for k, a, b in zip(engine.NAMES, start + lo * v9.WIDTH, start + hi * v9.WIDTH)},
            "block_order": v9.BLOCKS, "derived_order": ["h", "Omega_m", "sigma8", "D2"], "results": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--count", type=int, default=400)
    parser.add_argument("--output", type=Path, default=engine.OUTPUT)
    args = parser.parse_args()
    out = compute(args.data, args.work, args.jobs, args.count, args.output.with_suffix(".npz"))
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
