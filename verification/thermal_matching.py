"""Endpoint diagnostic, not an equation of state or a new V4 solution.

Compare V4's single a^-4 fluid with V7's entropy conversion after the
reheating sources shut off. Use relativistic neutrinos throughout, not
the 0.06 eV mass in the likelihood. No perturbations or cuts are changed.
"""

from __future__ import annotations

import math

from scipy.constants import G, c, parsec, sigma

import research_lqc_cuscuton_v4_hot_big_bang as v4
import research_lqc_cuscuton_v8_data_comparison as v8
from cuscuton_common import G_S0, G_STAR_REH, require


T_CMB_K = 2.7255
NEUTRINO_TO_PHOTON = (7 / 8) * (4 / 11)**(4 / 3)
# Photon mass density 4 sigma T^4 / c^3 divided by the critical density at h=1.
H100_S = 1e5 / (1e6 * parsec)
OMEGA_GAMMA_H2 = 32 * math.pi * G * sigma * T_CMB_K**4 / (3 * c**3 * H100_S**2)


def compare(point: dict) -> dict:
    """Match one vmf_comparison point in physical density units Omega_i h^2.

    First hold today's radiation and matter densities fixed. Then instead
    impose T_CMB, z_eq and the scalar density, releasing the 0.69 scalar
    fraction. Both shifts start from V4, not from each other. Matter charge
    means a^3 rho_m; its factor is not a refitted microscopic branching ratio.
    """
    thermal, charge = point["thermal_charge"], point["charge_injected_each_bounce"]
    q, dn, z = point["quanta_over_thermal"], point["delta_N_eff_total"], point["z_eq"]
    require(all(math.isfinite(x) and x >= 0 for x in (thermal, charge, q, dn, z)) and thermal > 0 and z > 0,
            "Invalid radiation point")
    require(math.isclose(q, charge / thermal, rel_tol=1e-10), "Inconsistent quanta charge")

    # a T g_s^(1/3) is conserved in the bath. Only the decoupled charge Q
    # retains its original a^4 rho; g_rho,late includes photons and standard nu.
    bath_per_photon = 1 + NEUTRINO_TO_PHOTON * v8.N_EFF_STANDARD
    gain = 2 * bath_per_photon / G_STAR_REH * (G_STAR_REH / G_S0)**(4 / 3)
    require(math.isclose(q / gain, NEUTRINO_TO_PHOTON * dn / bath_per_photon, rel_tol=1e-10),
            "Inconsistent Delta N_eff or entropy normalization")
    total_gain = (gain + q) / (1 + q)

    # V4 fixes rho_phi/rho_total, NOT rho_phi/(3 M_Pl^2 H^2). Retain
    # the weak screening correction, using the same rounded units as V7.
    s = v8.BENCHMARK["x_s_over_x0"]
    rho_over_x = 1 - 2 * s * math.expm1(-1 / s)  # delta0=1, x_today << 1
    rho100 = v8.today_x(1.0) * v4.E_B_BENCH_GEV**4
    scalar = v4.RHO_DE_OBS_GEV4 / rho100
    total = scalar / v4.OMEGA_DE_TODAY
    radiation = (total - scalar) / (2 + z)
    matter = (1 + z) * radiation

    # Replace the full radiation density, never add Q a second time.
    cmb = OMEGA_GAMMA_H2 * (bath_per_photon + NEUTRINO_TO_PHOTON * dn)
    ratio = cmb / radiation
    matched_total = scalar + (2 + z) * cmb
    shift = math.log(total_gain / ratio) / 4
    return {
        "quanta_fraction_early": q / (1 + q), "quanta_fraction_late": q / (gain + q),
        "thermal_charge_gain": gain, "delta_N_at_fixed_radiation": math.log(total_gain) / 4,
        "matter_charge_factor_at_fixed_density": total_gain**0.75,
        "h_v4": math.sqrt(total / rho_over_x), "omega_r_h2_v4": radiation, "omega_m_h2_v4": matter,
        "T_CMB_K": T_CMB_K, "omega_gamma_h2": OMEGA_GAMMA_H2, "omega_r_h2_cmb": cmb,
        "N_eff_implied_by_v4": (radiation / OMEGA_GAMMA_H2 - 1) / NEUTRINO_TO_PHOTON,
        "omega_r_relative_gap": ratio - 1, "z_eq_at_v4_matter": matter / cmb - 1,
        "omega_m_h2_at_fixed_z_eq": (1 + z) * cmb,
        "matched_H0_km_s_Mpc": 100 * math.sqrt(matched_total / rho_over_x),
        "matched_scalar_fraction": scalar / matched_total,
        "matched_delta_N": shift, "matched_matter_charge_factor": ratio * math.exp(3 * shift),
    }
