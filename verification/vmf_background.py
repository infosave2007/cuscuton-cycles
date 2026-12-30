"""Offline cross-checks against infosave2007/vmf, not a derivation of an NVG cycle.

* cf2aa70467d1425c8be3cbbcec51ad7cfb8dbf4d: verification/nvg_cyclic_bounce.py,
  exact_bounce and compute_bounce_state (one conserved constant-w fluid).
* 7fdc88799ff71ec9a7d868a761209f1c3bb6ea23: research_notes/session_2026_12_unified_system/
  verify_H3_nvg_embedding/{v1_background_phase,v3_v6_rest}.py (phase, density, clock).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import i0e

import research_lqc_cuscuton_v7_origin_structure as v7
import research_lqc_cuscuton_v9_action_posteriors as v9
from cuscuton_common import ALPHA_SQRT, M_PL_GEV, cuscuton_screened_bg, require, screened_gravity_ratios


def _bounce_errors(w: float, delta0: float = 0.0, x_s: float = 0.05) -> dict:
    """Integrate (q, ln a) from the bounce in both directions; no square-root branch."""
    # vmf: tau=t/t_char. Local unit: M_Pl/E_b^2, hence t_char=sqrt(3) local units.
    t_char = math.sqrt(3)
    tau = np.linspace(-5, 5, 101)

    def rhs(_, state):
        *_, drho_dx, H, rho = cuscuton_screened_bg(state[0], delta0, x_s)
        return ALPHA_SQRT * (1 + w) * rho / drho_dx, H

    q, log_a = np.zeros((2, len(tau)))
    for sign in (-1, 1):
        mask = sign * tau > 0
        sol = solve_ivp(rhs, (0, sign * 5 * t_char), (0, 0), method="DOP853",
                        dense_output=True, rtol=2e-12, atol=1e-14)
        require(sol.success, sol.message)
        q[mask], log_a[mask] = sol.sol(tau[mask] * t_char)
    x, *_, H, rho = cuscuton_screened_bg(q, delta0, x_s)
    slope = np.array([screened_gravity_ratios(u, delta0, x_s)[1] for u in x])
    Hdot = -0.5 * (1 + w) * rho * slope

    # Closed form of vmf exact_bounce, re-evaluated locally without importing vmf.
    n = 3 * (1 + w)
    z = n * tau / 2
    y = 1 / (1 + z**2)
    errors = {"a": np.exp(log_a) - y**(-1 / n), "density_ratio": rho - y,
              "H_tchar": H * t_char - z * y,
              "dH_dt_tchar2": Hdot * t_char**2 - n / 2 * (1 - z**2) * y**2}
    return {key: float(np.max(np.abs(value))) for key, value in errors.items()}


def clock_advance(delta0: float, x_s: float) -> float:
    """mu^2 DeltaPsi/(E_b^2 M_Pl), q=0..pi. x_s is in E_b^4, NOT x_s/x_today."""
    # Integral of exp(-cos^2(q)/x_s) is pi*exp(-u)*I_0(u); avoid overflow at small x_s.
    return 2 * math.pi / math.sqrt(3) * (1 + 2 * delta0 * float(i0e(0.5 / x_s)))


def _scale_ratios(point: dict) -> dict:
    """Invert the V8 calibration at the pivot, not a new spectrum or integrated variance."""
    energy, g, response = (point[k] for k in ("E_b_GeV", "modulation_g", "expected_at_fixed_quanta"))
    require(all(math.isfinite(v) and v > 0 for v in (energy, g, response)), "Invalid V8 calibration")
    sigma_chi = M_PL_GEV * math.sqrt(v7.A_S) / (g * response)
    # vmf master uses W0^4; the H3 condensate instead has B=lambda W0^4/4.
    w0 = 0.859  # GeV
    bag = 1.05 * w0**4 / 4
    return {"sigma_chi_over_W0": sigma_chi / w0, "E_b4_over_B": energy**4 / bag,
            "E_b4_over_W04": (energy / w0)**4}


def compare(points: dict) -> dict:
    """Compare the common unscreened limit, then test the separate clock and scale claims."""
    errors = {name: _bounce_errors(w) for name, w in (("dust", 0), ("radiation", 1 / 3), ("stiff", 1))}
    require(all(v < 1e-9 for row in errors.values() for v in row.values()), "Unscreened bounce mismatch")
    control = {"w": 1 / 3, "delta0": 1, "x_s": 0.05}
    screened = _bounce_errors(**control)
    require(screened["H_tchar"] > 1e-2, "Finite screening did not change H(t)")
    clock = v9.one_cycle_potential(delta0=1, x_s=0.001)
    exact = clock_advance(clock["delta0"], clock["x_s"])
    numeric = clock["Psi_range_per_half_period"]
    require(abs(numeric - exact) < 1e-10, "V9 clock integral mismatch")
    return {"unscreened_max_abs_errors": errors,
            "screened_control": {**control, "max_abs_errors": screened},
            "v9_clock": {"delta0": clock["delta0"], "x_s": clock["x_s"], "analytic": exact, "numeric": numeric},
            "scale_ratios": {name: _scale_ratios(point) for name, point in points.items()}}
