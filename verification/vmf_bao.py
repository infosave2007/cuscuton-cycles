"""DESI DR2 geometry check on the same 13 measurements used by V8 and VMF F109.

Each flat expansion history is held fixed; only the distance scale is profiled.
F109 controls include shapes selected on these data. This is neither a joint
likelihood nor an independent data set or a model-selection statistic.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

DATA = Path(__file__).parent / "data" / "vmf_bao.json"
C_OVER_100 = 299792.458 / 100


def _control(p: dict, N: np.ndarray) -> np.ndarray:
    """Flat CPL with the radiation convention of F109, part A (not V8's)."""
    matter = p["Omega_m"]
    radiation = 4.15e-5 / p["h_for_radiation"] ** 2
    de = np.exp(-3 * ((1 + p["w0"] + p["wa"]) * N - p["wa"] * np.expm1(N)))
    return np.sqrt(matter * np.exp(-3 * N) + radiation * np.exp(-4 * N)
                   + (1 - matter - radiation) * de)


def _distances(N, E, z, quantities):
    """Return D_X H0/c, integrating dz/E = -exp(-N) dN/E without extrapolation."""
    N, E = np.asarray(N, dtype=float), np.asarray(E, dtype=float)
    at = -np.log1p(z)
    if (N.ndim != 1 or N.shape != E.shape or N.size < 2
            or not np.all(np.diff(N) > 0) or N[0] > at.min() or N[-1] != 0):
        raise ValueError("Need increasing N covering DESI redshifts through N=0")
    if not np.all(np.isfinite(E) & (E > 0)) or not np.isclose(E[-1], 1, rtol=1e-7):
        raise ValueError("Need positive finite E=H/H0 with E(0)=1")
    integrand = CubicSpline(N, np.exp(-N) / E, extrapolate=False)
    primitive = integrand.antiderivative()
    dm = primitive(0) - primitive(at)
    dh = integrand(at) / (1 + z)
    if not np.all((dm > 0) & (dh > 0)):
        raise ValueError("Nonpositive interpolated distances; check history sampling")
    distances = {"DM_over_rs": dm, "DH_over_rs": dh, "DV_over_rs": np.cbrt(z * dm**2 * dh)}
    return np.array([distances[q][i] for i, q in enumerate(quantities)])


def compare(histories: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict:
    """Compare {label: (N=ln(a/a_today), E=H/H0)} with frozen F109 controls."""
    data = json.loads(DATA.read_text(encoding="utf-8"))
    z = np.array(data["desi_z"])
    lower = np.linalg.cholesky(data["desi_cov"])
    y = np.linalg.solve(lower, data["desi_val"])

    def profile(N, E, source=None):
        # Whiten by L^{-1}, LL^T = covariance. Fit A=c/(100 h r_d) analytically.
        x = np.linalg.solve(lower, _distances(N, E, z, data["desi_qty"]))
        A = (x @ y) / (x @ x)

        def chi2(scale):
            residual = scale * x - y
            return float(residual @ residual)

        row = {"chi2": chi2(A), "h_rd_Mpc": float(C_OVER_100 / A)}
        if source is not None:
            row["source_chi2"] = source["chi2"]
            # F19 at fixed F80 matter density only reports its profiled chi2.
            if "h_rd_Mpc" in source:
                row["source_h_rd_Mpc"] = source["h_rd_Mpc"]
                row["chi2_at_source_h_rd"] = chi2(C_OVER_100 / source["h_rd_Mpc"])
        return row

    N = np.linspace(-np.log1p(z.max()), 0, 2049)
    controls = {name: profile(N, _control(p, N), p) for name, p in data["controls"].items()}
    for name, row in controls.items():
        reproduced = row.get("chi2_at_source_h_rd", row["chi2"])
        if not abs(reproduced - row["source_chi2"]) < 1e-8:
            raise ArithmeticError(f"DESI control does not reproduce F109: {name}")
    return {
        "n_desi_points": len(z),
        "bundle_sha256": data["bundle_sha256"],
        "models": {name: profile(*history) for name, history in histories.items()},
        "controls": controls,
    }
