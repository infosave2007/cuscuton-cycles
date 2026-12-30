"""Shared physics kernels, numerical helpers, and I/O routing for cuscuton-cycles."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Callable

import numpy as np


ALPHA_SQRT = math.sqrt(3.0 / 4.0)
M_PL_GEV = 2.435e18
A_S_PLANCK = 2.10e-9
M_STAR_MAX_GEV = math.sqrt(1e-7) * M_PL_GEV  # 7.70014e14 GeV from the adopted external limit alpha_H < 1e-7
RHO_DE_OBS_GEV4 = (2.25e-12) ** 4  # 2.56289e-47 GeV^4 observed dark-energy density
E_B_BENCH_GEV = 2.20e16
# Radiation temperature at Omega_r=1/2 in the V4 benchmark; checked by V4.
T_REH_BENCH_GEV = 4.14537214e10
T0_CMB_GEV = 2.348e-13
G_STAR_REH = 106.75
G_S0 = 3.91
K_CMB_PIVOT_GEV = 0.05 * (1.9732698e-16 / 3.08567758e22)  # k_CMB = 0.05 Mpc^-1 in GeV


def require(cond: bool, msg: str = "Verification check failed") -> None:
    """Runtime invariant check that cannot be stripped by `python -O`."""
    if not cond:
        raise RuntimeError(msg)


def resolve_out_json(default_path: Path) -> Path:
    """Route JSON output to CUSCUTON_OUTPUT_DIR when set (non-mutating --check mode)."""
    env_dir = os.environ.get("CUSCUTON_OUTPUT_DIR")
    if env_dir:
        out_dir = Path(env_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir / default_path.name
    return default_path


def resolve_input_json(default_path: Path) -> Path:
    """Resolve an upstream JSON artifact, preferring CUSCUTON_OUTPUT_DIR when present."""
    env_dir = os.environ.get("CUSCUTON_OUTPUT_DIR")
    if env_dir:
        candidate = Path(env_dir) / default_path.name
        if candidate.exists():
            return candidate
    return default_path


def V_compact_periodic(
    phi: np.ndarray | float,
    V_DE: float = 0.005,
    V_ek: float = 0.40,
    P: float = 4.0,
    kappa: float = 2.5,
    skew: float = 0.4,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Even periodic plateau-well potential; skew reshapes the well without breaking parity."""
    u = 2.0 * np.pi * phi / P
    us = u - skew * np.sin(u)
    dus_dphi = (2.0 * np.pi / P) * (1.0 - skew * np.cos(u))
    e = np.exp(kappa * (np.cos(us) - 1.0))
    val = V_DE - (V_DE + V_ek) * e
    dval = (V_DE + V_ek) * kappa * np.sin(us) * e * dus_dphi
    return val, dval


def cuscuton_screened_bg(
    q: np.ndarray | float,
    delta0: float = 1.0,
    x_s: float = 0.002,
) -> tuple:
    """Two-scale C^inf X > 0 screened LQC-Cuscuton parametric functions."""
    x = np.cos(q) ** 2
    c2q = np.cos(2.0 * q)
    s2q = np.sin(2.0 * q)
    e = np.exp(-x / x_s)
    f = x + delta0 * e
    drho_dx = 1.0 + 2.0 * delta0 * e
    H = (ALPHA_SQRT / 3.0) * s2q
    rho_q = x - 2.0 * delta0 * x_s * np.expm1(-x / x_s)
    return x, c2q, s2q, e, f, drho_dx, H, rho_q


def screened_gravity_ratios(x: float, delta0: float, x_s: float) -> tuple[float, float]:
    """Background 3H²/rho and d(3H²)/d rho, not a perturbative Newton constant."""
    if delta0 == 0 or x_s <= 0:
        return 1.0 - x, 1.0 - 2.0 * x
    u = x / x_s
    avg = -math.expm1(-u) / u if u else 1.0
    return ((1.0 - x) / (1.0 + 2.0 * delta0 * avg),
            (1.0 - 2.0 * x) / (1.0 + 2.0 * delta0 * math.exp(-u)))


def invert_screened_rho_to_x(rho: float, delta0: float, x_s: float) -> float:
    """Invert rho(x) = x + 2 * delta0 * x_s * (1 - exp(-x / x_s)) for x >= 0."""
    if rho <= 0.0:
        return 0.0
    if delta0 == 0.0 or x_s <= 0.0:
        return rho
    if rho > 750.0 * x_s + 2.0 * delta0 * x_s:
        return rho - 2.0 * delta0 * x_s

    x = rho / (1.0 + 2.0 * delta0) if rho < x_s else max(rho - 2.0 * delta0 * x_s, 0.0)
    for _ in range(12):
        ratio = x / x_s
        e = math.exp(-ratio) if ratio < 700.0 else 0.0
        fx = x - 2.0 * delta0 * x_s * math.expm1(-ratio) - rho
        if abs(fx) <= 1e-14 * rho:
            return x
        dfx = 1.0 + 2.0 * delta0 * e
        dx = fx / dfx
        x = max(0.0, x - dx)
    raise ArithmeticError(f"Screened density inversion failed at rho={rho}, x_s={x_s}, delta0={delta0}")


def cuscuton_frame_rates(H, K, v, Vp) -> tuple:
    """Scalar perturbations on constant-Psi slices: d(u, z)/dt = A (u, z).

    u=delta phi and z is the curvature perturbation where delta Psi=0; v=phidot,
    K=k^2/a^2, M_Pl=1. The cuscuton equation sets delta theta=0 on these slices.
    No Hdot and no division by H occur, so A is finite wherever v != 0.
    Returns A_uu, A_uz, A_zu, A_zz.
    """
    Y = v * v / 2
    S = K + 3 * Y
    return (Vp / v - 2 * K * Vp / (v * S), 2 * K * (K - Y) / (v * S),
            3 * H * Vp / S - v / 2, -4 * H * K / S)


def cuscuton_frame_to_comoving(H, Hdot, K, v, a3) -> tuple:
    """Rows of (zeta, p=a^3 Q_s zetadot) in terms of (u, z)."""
    Y = v * v / 2
    c = -a3 * (K + 3 * Y) / (4 * (H * H * K + Y * (3 * H * H + Hdot + Y)))
    return ((-H / v, 1), (c * v * (6 * H * H + 2 * Hdot + v * v), c * 4 * H * K))


def cuscuton_frame_norm(K: float, v: float, a3: float) -> np.ndarray:
    """Diagonal of the canonical map making a short-wave (u, z) transfer a rotation."""
    g = a3 * (K + 1.5 * v * v) / v
    s = v / (2.0 * math.sqrt(K))
    return np.array([math.sqrt(g * s), math.sqrt(g / s)])


def smooth_hubble_gate(H: float, H_sw: float = 0.01) -> float:
    """S(theta/3), with future normal u_mu=-d_mu Psi/sqrt(2X) for positive Psidot."""
    if H <= 0.0:
        return 0.0
    h2 = H * H
    h4 = h2 * h2
    return h4 / (h4 + H_sw**4)


def make_twofield_ekpyrotic(
    c_ek: float,
    A_turn: float,
    V0: float = 0.5,
    c_ek2: float | None = None,
) -> tuple[float, float, Callable[[float], tuple[float, float, float]], Callable[[float, float], tuple[float, float, float, float, float, float]]]:
    """Construct smooth 2-field ekpyrotic kinetic coupling b(phi) and potential W(phi, sig)."""
    eps_ek = 0.5 * c_ek**2
    r_beta = (1.0 + 1.01755 * (eps_ek - 1.0)) / (2.0 * eps_ek)
    beta = r_beta * c_ek
    if c_ek2 is None:
        c_ek2 = 10.0 if c_ek == 6.0 else max(10.0, 1.5 * c_ek)

    def b_all(phi: float) -> tuple[float, float, float]:
        phi_shift = phi + 0.1
        wb = 0.08
        s = math.sqrt(phi_shift * phi_shift + wb * wb)
        b = -0.5 * beta * (phi_shift + s)
        bp = -0.5 * beta * (1.0 + phi_shift / s)
        bpp = -0.5 * beta * (wb * wb / (s**3))
        return b, bp, bpp

    def W_all(phi: float, sig: float) -> tuple[float, float, float, float, float, float]:
        # Factor out the largest exponent: no overflow or artificial flat tails.
        a1, a2 = c_ek * phi, -c_ek2 * phi
        shift = max(a1, a2)
        e1, e2 = math.exp(a1 - shift), math.exp(a2 - shift)
        denom = e1 + e2
        slope = (c_ek * e1 - c_ek2 * e2) / denom
        V_ek_val = -V0 * math.exp(-shift) / denom
        V_ek_p = -V_ek_val * slope
        V_ek_pp = V_ek_val * (2.0 * slope**2 - (c_ek**2 * e1 + c_ek2**2 * e2) / denom)
        phi_c, w_t = -0.15, 0.15
        u = (phi - phi_c) / w_t
        g = math.exp(-0.5 * u * u)
        gp = -(u / w_t) * g
        gpp = ((u * u - 1.0) / (w_t * w_t)) * g
        return (
            V_ek_val + A_turn * sig * g,
            V_ek_p + A_turn * sig * gp,
            A_turn * g,
            V_ek_pp + A_turn * sig * gpp,
            A_turn * gp,
            0.0,
        )

    return eps_ek, beta, b_all, W_all


def covariant_entropic_params(
    phi: float,
    phid: float,
    sig: float,
    sigd: float,
    b_all: Callable[[float], tuple[float, float, float]],
    W_all: Callable[[float, float], tuple[float, float, float, float, float, float]],
) -> tuple[float, float, float, float, float]:
    """Compute exact covariant entropic turn rate and effective mass^2 (with R_fs & W_NN)."""
    b, bp, bpp = b_all(phi)
    eb = math.exp(b)
    e2b = eb * eb
    _, Wp, Ws, Wpp, Wps, Wss = W_all(phi, sig)
    Sd = math.sqrt(phid**2 + e2b * sigd**2)
    N_phi = -eb * sigd / Sd
    N_sig = (phid / eb) / Sd
    W_N = N_phi * Wp + N_sig * Ws
    thd = -W_N / Sd
    Dpp = Wpp
    Dps = Wps - bp * Ws
    Dss = Wss + bp * e2b * Wp
    W_NN = N_phi * N_phi * Dpp + 2.0 * N_phi * N_sig * Dps + N_sig * N_sig * Dss
    R_fs = -2.0 * (bpp + bp * bp)
    m_eff2 = W_NN + 0.5 * R_fs * (Sd * Sd) + 3.0 * (thd * thd)
    return Sd, thd, m_eff2, R_fs, W_NN


def compute_cmb_pivot_efolds(
    E_b_GeV: float,
    T_reh_GeV: float,
    k_num: float = 0.01,
    *,
    a_b: float = 1.0,
) -> dict[str, float]:
    """Estimate ln(k_num/k_CMB) using kination and adiabatic expansion, not a V4 ODE integral."""
    if min(E_b_GeV, T_reh_GeV, k_num, a_b) <= 0:
        raise ValueError("Pivot scales and the bounce scale factor must be positive")
    H_b = E_b_GeV**2 / (math.sqrt(12.0) * M_PL_GEV)
    H_reh = math.sqrt(math.pi**2 * G_STAR_REH / 90.0) * (T_reh_GeV**2) / M_PL_GEV
    ln_a0_over_ab = (
        (1.0 / 3.0) * math.log(H_b / H_reh)
        + math.log(T_reh_GeV / T0_CMB_GEV)
        + (1.0 / 3.0) * math.log(G_STAR_REH / G_S0)
    )
    ln_kb_over_kcmb = math.log(H_b / K_CMB_PIVOT_GEV) - ln_a0_over_ab
    dN_pivot = ln_kb_over_kcmb - math.log(a_b / (math.sqrt(12.0) * k_num))
    return {
        "ln_a0_over_ab": ln_a0_over_ab,
        "ln_kb_over_kcmb": ln_kb_over_kcmb,
        "dN_pivot": dN_pivot,
    }


def extrapolate_cmb_observables(
    P_R_num: float,
    P_t_num: float,
    n_s: float,
    n_t: float,
    dN_pivot: float = 56.94,
) -> dict:
    """Power-law extrapolation; valid only conditionally on the assumed tilts and pivot."""
    P_R_cmb = P_R_num * math.exp(-(n_s - 1.0) * dN_pivot)
    P_t_cmb = P_t_num * math.exp(-n_t * dN_pivot)
    r_cmb = P_t_cmb / P_R_cmb
    rho_c_cmb_Mpl4 = A_S_PLANCK / P_R_cmb
    E_b_cmb_GeV = (rho_c_cmb_Mpl4**0.25) * M_PL_GEV
    H_b_cmb_GeV = math.sqrt(rho_c_cmb_Mpl4 / 12.0) * M_PL_GEV
    return {
        "dN_pivot": dN_pivot,
        "P_R_cmb": P_R_cmb,
        "P_t_cmb": P_t_cmb,
        "r_cmb": r_cmb,
        "rho_c_cmb_Mpl4": rho_c_cmb_Mpl4,
        "E_b_cmb_GeV": E_b_cmb_GeV,
        "H_b_cmb_GeV": H_b_cmb_GeV,
    }
