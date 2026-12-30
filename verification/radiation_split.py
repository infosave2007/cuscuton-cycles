"""Superhorizon split of the V7 modulated mode after reheating.

Both radiation components have w=1/3 and zero anisotropic stress. Their sum
therefore sources the metric exactly as in V6. Integrate each independently
in that metric; only the thermal component receives the V7 source. This is
not a photon or collisionless Boltzmann hierarchy.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp

import research_lqc_cuscuton_v7_origin_structure as v7
from cuscuton_common import require


def _radiation_rates(b, u, pi, fluids, charge):
    """V6 exchange_rates in cosmic time for C=a^4 rho, D=a^4 delta rho, J=a^3 q.

    No division by a vanishing thermal density at the bounce. Q's charge
    is constant; its perturbations are not fixed to zero after the bounce.
    """
    a, alpha = math.exp(b["N"]), b["alpha"][1]

    def rates(C, D, J, F):
        source = a**4 * F
        # The +1 multiplying v is the unit modulation d ln c_r.
        return (-4 * b["H"] * C * alpha - a * b["K"] * J + source * (4 * pi + b["v"] * (1 + alpha)),
                ((D + 4 * C * alpha) / 3 + source * u) / a)

    C, D, J, D_Q, J_Q = fluids
    return (a**4 * b["Fr"] * b["v"], *rates(C, D, J, b["Fr"]), *rates(charge, D_Q, J_Q, 0.0))


def compare(ref: dict, *, rtol: float = 1e-9) -> dict:
    """Responses per d ln c_r=1 with d ln c_m=3/4; S_ij=3(zeta_i-zeta_j)."""
    charge = ref.get("rho_r0", 0.0)
    model = v7.ModulatedCycle(ref["k0"], ref["x_s"], rtol, params=ref.get("params"))
    initial = model.start(ref["phi"], charge)
    require(not initial[6:].reshape(8, 2)[:, 1].any(), "Modulation must start with zero perturbations")
    # Keep the two original V7 columns intact; append C_th, D_th, J_th, D_Q, J_Q.
    size = len(initial)
    y = np.concatenate([initial, np.zeros(5)])
    pert_atol = np.repeat([1e-75, 1e-75, 1e-12, 1e-75, 1e-75, 1e-90, 1e-90, 1e-12], 2)

    def run(y0, branch, stop, direction, atol, max_step):
        base = model.rhs(branch, 1.0)

        def rhs(t, state):
            core = state[:size]
            b = model.observe(core, branch, 1.0)
            u, pi_scaled = core[6:].reshape(8, 2)[:2, 1]
            extra = _radiation_rates(b, u, pi_scaled * math.sqrt(b["W2"]), state[size:], charge)
            return np.concatenate([base(t, core), np.array(extra) / math.sqrt(b["H"]**2 + b["W2"])])

        def event(_t, state):
            return stop(model.background(state, branch))

        event.terminal, event.direction = True, direction
        sol = solve_ivp(rhs, (0, 5000), y0, method="DOP853", events=event, rtol=rtol,
                        atol=[*atol, *pert_atol, *([1e-30] * 5)], max_step=max_step)
        require(sol.status == 1, f"Radiation split: {branch} branch failed: {sol.message}")
        return sol.y_events[0][0].copy()

    # Match FullCycle.cycle's switch from densities to log densities.
    y = run(y, "bounce", lambda b: b["rho"] - 0.9, -1, [1e-12, 1e-12, 1e-26, 1e-50, 1e-12, 1e-10], 0.05)
    y[2:4] = np.log(y[2:4])
    y = run(y, "density", lambda b: b["N"] - 30.0, 1, [1e-11, 1e-71, 1e-10, 1e-10, 1, 1e-10], 0.5)
    b = model.observe(y[:size], "density", 1.0)
    a, H, W2 = math.exp(b["N"]), b["H"], b["W2"]
    k_over_aH = math.sqrt(b["K"]) / H
    require(k_over_aH < 1e-4, "Split requires a superhorizon mode at readout")
    C, D, J, D_Q, J_Q = y[size:]
    require(C > 0 and abs(b["v"] * b["Fr"]) * a**4 < 1e-10 * H * C and
            abs(b["v"] * b["Fm"]) < 1e-10 * H * b["rm"], "Reheating not finished")

    # Compare independently integrated densities, density perturbations and
    # momentum potentials to the unsplit solution, in units of total rho_r.
    z, dr, qr, dm = y[6:size].reshape(8, 2)[2:6, 1]
    total = b["rr"] * a**4
    error = max(abs(C + charge - total), abs(D + D_Q - dr * W2 * a**4),
                a * H * abs(J + J_Q - qr * math.sqrt(W2) * a**3)) / total
    require(error < 1e-7, "Radiation components do not reproduce V7")
    z_th = z + D / (4 * C)
    z_Q = z + D_Q / (4 * charge) if charge else None
    z_m = z + dm * W2 / (3 * b["rm"])
    z_r = z + dr * W2 / (4 * b["rr"])
    fraction = charge / (charge + C)
    expected = 0.25 * (1 - fraction)
    require(abs(z_th - 0.25) < 1e-6 and abs(z_m - v7.MATTER_POWER / 3) < 1e-6 and
            (z_Q is None or abs(z_Q) < 1e-7) and abs(z_r - expected) < 1e-6,
            "Split differs from the weak-reheating, fixed-Q prediction")
    result = {"N": b["N"], "k_over_aH": k_over_aH, "quanta_fraction": fraction,
              "zeta_thermal": z_th, "zeta_Q": z_Q, "zeta_m": z_m, "zeta_total_radiation": z_r,
              "S_m_thermal": 3 * (z_m - z_th), "S_Q_thermal": 3 * (z_Q - z_th) if charge else None,
              "S_total_radiation_m": 3 * (z_r - z_m), "expected_zeta_total_radiation": expected,
              "max_additivity_error": error}
    return {key: float(value) if value is not None else None for key, value in result.items()}
