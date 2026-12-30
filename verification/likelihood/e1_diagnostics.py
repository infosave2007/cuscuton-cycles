"""Rank-based diagnostics for independent, unweighted Metropolis chains.

Vehtari et al. (2021), https://doi.org/10.1214/20-BA1221.
These diagnose the proposal chains, not the subsequent importance weights.
"""

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.special import ndtri
from scipy.stats import rankdata


def _normal_scores(x):
    # Pool the chains and use midranks: Metropolis rejections produce ties.
    ranks = rankdata(x, method="average").reshape(x.shape)
    return ndtri((ranks - 3 / 8) / (x.size + 1 / 4))


def _variances(x):
    within = x.var(axis=1, ddof=1).mean()
    pooled = (1 - 1 / x.shape[1]) * within + x.mean(axis=1).var(ddof=1)
    return within, pooled


def _r_hat(x):
    within, pooled = _variances(x)
    if within <= 0:
        raise ValueError("Undefined R-hat: no variation within split chains")
    return np.sqrt(pooled / within)


def _ess(x):
    """Multi-chain autocorrelations and Geyer's initial monotone sequence."""
    within, pooled = _variances(x)
    if pooled <= 0:
        raise ValueError("Undefined ESS: constant draws or tail indicator")
    n = x.shape[1]
    # Zero-pad to avoid wrapping the end of a chain onto its beginning.
    size = next_fast_len(2 * n - 1)
    ft = rfft(x - x.mean(axis=1, keepdims=True), n=size, axis=1)
    acov = irfft(np.mean(abs(ft)**2, axis=0), n=size)[:n] / n
    rho = 1 - (within - acov) / pooled
    rho[0] = 1

    # Stop at the first nonpositive pair. As in Stan's posterior package,
    # keep a final positive even lag at half weight and bound antithetic ESS.
    pair_count = (n - 4) // 2
    pairs = rho[:2 * pair_count].reshape(-1, 2).sum(axis=1)
    stop = np.flatnonzero(pairs <= 0)
    if stop.size:
        pairs = pairs[:stop[0]]
    tau = -1 + 2 * np.minimum.accumulate(pairs).sum() + max(0, rho[2 * len(pairs)])
    return x.size / max(tau, 1 / np.log10(x.size))


def diagnostics(samples):
    """Return split R-hat, bulk ESS and tail ESS for (chain, step, parameter).

    Pass post-warmup draws in time order. For odd lengths omit the central
    draw from each chain. Require at least two chains and six draws per half.
    """
    x = np.asarray(samples)
    if x.ndim != 3 or x.shape[0] < 2 or x.shape[1] < 12 or x.shape[2] < 1:
        raise ValueError("Expected (chains >= 2, steps >= 12, parameters >= 1)")
    if x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError("Expected finite real draws")
    half = x.shape[1] // 2
    split = np.concatenate((x[:, :half], x[:, -half:]), axis=0)
    if np.any(split.min(axis=1) == split.max(axis=1)):
        raise ValueError("Constant parameter in a split chain")

    r_hat, bulk, tail = [], [], []
    for draws in np.moveaxis(split, 2, 0):
        lo, median, hi = np.quantile(draws, [0.05, 0.5, 0.95])
        z = _normal_scores(draws)
        folded = _normal_scores(abs(draws - median))
        r_hat.append(float(max(_r_hat(z), _r_hat(folded))))
        bulk.append(float(_ess(z)))
        tail.append(float(min(_ess(draws <= lo), _ess(draws >= hi))))
    return {"r_hat_max": max(r_hat), "bulk_ess_min": min(bulk), "tail_ess_min": min(tail),
            "r_hat": r_hat, "bulk_ess": bulk, "tail_ess": tail}
