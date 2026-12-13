#!/usr/bin/env python3
"""
V3-Observables verification for the standalone screened LQC-Cuscuton cyclic
cosmology:

1. Finite-difference delta-N local non-Gaussianity f_NL^local of the 2-field
   bent-trajectory conversion model, with step-size convergence check against
   Planck 2018 (f_NL^local = -0.9 +/- 5.1).
2. 3+1D nonlinear scalar lattice at 12^3 and 16^3 grid points including a
   linear comoving Poisson diagnostic (not a calculated spacetime metric).
3. Conditional bounce energy scale from the V2 spectrum and Planck A_s,
   separating input bounds from the actual scale inequalities tested here.

Scientific honesty notice:
- Standalone effective Cuscuton-cyclic cosmology (NOT derived from NVG's action;
  rho_c is a free gravity-scale input).
- 3D Poisson potential Phi(x, t) is evaluated perturbatively as a diagnostic on
  the spatially averaged lattice metric (not full 3+1D dynamical Einstein NR).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from cuscuton_common import (
    ALPHA_SQRT,
    A_S_PLANCK,
    E_B_BENCH_GEV,
    M_PL_GEV,
    M_STAR_MAX_GEV,
    T_REH_BENCH_GEV,
    V_compact_periodic,
    compute_cmb_pivot_efolds,
    extrapolate_cmb_observables,
    make_twofield_ekpyrotic,
    require,
    resolve_input_json,
    resolve_out_json,
)


OUT_JSON = Path(__file__).with_name("research_lqc_cuscuton_v3_observables.json")
V2_JSON = Path(__file__).with_name("research_lqc_cuscuton_v2_complete.json")


def section1_nonlinear_fnl_local() -> dict:
    """Compute a nonlinear delta-N f_NL^local estimate with a step convergence check."""
    c_ek = 6.0
    eps_ek, _, b_all, _ = make_twofield_ekpyrotic(c_ek=c_ek, A_turn=0.80)

    t_init = -1e4
    p_ek = 1.0 / eps_ek
    H_init = p_ek / t_init
    phidot_init_0 = 2.0 / (c_ek * t_init)
    rho_init = 3.0 * H_init**2
    V_target = rho_init - 0.5 * phidot_init_0**2
    _, _, _, W_ref = make_twofield_ekpyrotic(c_ek=c_ek, A_turn=0.80)
    phi_init_0 = brentq(lambda p: W_ref(p, 0.0)[0] - V_target, 0.5, 10.0)
    q_init = -math.acos(math.sqrt(rho_init))

    def compute_N_of_sig(sig0: float, A_turn: float) -> float:
        _, _, _, W_all = make_twofield_ekpyrotic(c_ek=c_ek, A_turn=A_turn)
        v_s = W_all(phi_init_0, sig0)[0]
        phid0 = -math.sqrt(2.0 * (rho_init - v_s))

        def rhs(_t: float, y: np.ndarray) -> list[float]:
            _la, phi, phid, sig, sigd, q = y
            H = (ALPHA_SQRT / 3.0) * math.sin(2.0 * q)
            b, bp, _ = b_all(float(phi))
            e2b = math.exp(2.0 * b)
            _, Wp, Ws, _, _, _ = W_all(float(phi), float(sig))
            Qt = phid**2 + e2b * sigd**2
            return [
                H,
                phid,
                -3.0 * H * phid + bp * e2b * sigd**2 - Wp,
                sigd,
                -(3.0 * H + 2.0 * bp * phid) * sigd - Ws / e2b,
                ALPHA_SQRT * Qt,
            ]

        def ev(_t: float, y: np.ndarray) -> float:
            return y[5] - 0.35 * math.pi

        ev.terminal = True
        sol = solve_ivp(
            rhs,
            (t_init, 500.0),
            [0.0, phi_init_0, phid0, sig0, 0.0, q_init],
            events=ev,
            method="DOP853",
            rtol=1e-13,
            atol=1e-15,
        )
        require(sol.success and len(sol.t_events[0]) == 1)
        return float(sol.y[0, -1])

    def eval_fnl(A_turn: float, ds: float) -> dict:
        N0 = compute_N_of_sig(0.0, A_turn)
        Np = compute_N_of_sig(+ds, A_turn)
        Nm = compute_N_of_sig(-ds, A_turn)
        N_s = (Np - Nm) / (2.0 * ds)
        N_ss = (Np - 2.0 * N0 + Nm) / (ds**2)
        fNL = (5.0 / 6.0) * N_ss / (N_s**2)
        return {"A_turn": A_turn, "delta_sig": ds, "N_s": N_s, "N_ss": N_ss, "f_NL_local": fNL}

    # Primary A_turn = 0.80 step convergence check
    res_1e4 = eval_fnl(0.80, 1e-4)
    res_5e5 = eval_fnl(0.80, 5e-5)
    conv_diff = abs(res_1e4["f_NL_local"] - res_5e5["f_NL_local"])
    require(conv_diff < 0.05, f"f_NL step convergence failed: diff={conv_diff}")
    require(abs(res_1e4["f_NL_local"] - (-0.9)) < 10.2, "f_NL outside Planck 2-sigma")

    rows = [eval_fnl(0.10, 1e-4), eval_fnl(0.30, 1e-4), res_1e4]
    return {
        "planck_2018_f_NL_local": "-0.9 +/- 5.1",
        "primary_A_turn_0p80_convergence_diff": conv_diff,
        "primary_A_turn_0p80_step_5e5": res_5e5,
        "A_turn_scan": rows,
        "sigma_from_planck_central_0p80": abs(res_1e4["f_NL_local"] - (-0.9)) / 5.1,
    }


def comoving_density(delta_rho: np.ndarray, delta_phi: np.ndarray, H: float, phidot: float) -> np.ndarray:
    """Linear scalar diagnostic: delta rho - 3 H delta q, delta q = -phidot * delta phi."""
    return delta_rho + 3.0 * H * phidot * delta_phi


def section2_3d_lattice_and_poisson(N3: int = 16) -> list[dict]:
    """Run a nonlinear scalar lattice across cycles + 3D comoving Poisson diagnostic."""
    L3 = 20.0
    dx3 = L3 / N3
    g1 = np.linspace(0.0, L3, N3, endpoint=False)
    X3, Y3, Z3 = np.meshgrid(g1, g1, g1, indexing="ij")
    kx = 2.0 * np.pi * np.fft.fftfreq(N3, d=dx3)
    ky = 2.0 * np.pi * np.fft.fftfreq(N3, d=dx3)
    kz = 2.0 * np.pi * np.fft.rfftfreq(N3, d=dx3)
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    K2_3D = KX**2 + KY**2 + KZ**2
    # The real first derivative vanishes for the Nyquist cosine at grid sites.
    # Retain its power in the evolution Laplacian and mean-energy constraint.
    if N3 % 2 == 0:
        KX[N3 // 2, :, :] = 0
        KY[:, N3 // 2, :] = 0
        KZ[:, :, N3 // 2] = 0

    delta0, x_s = 1.0, 0.002
    P_p, V_DE_p, V_ek_p = 4.0, 0.005 + 2.0 * delta0 * x_s, 0.40

    def V_p(phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return V_compact_periodic(phi, V_DE=V_DE_p, V_ek=V_ek_p, P=P_p)

    Ntot = N3**3

    def rhs_3d(_t: float, y: np.ndarray) -> np.ndarray:
        ln_a, q = y[0], y[1]
        phi = y[2 : 2 + Ntot].reshape((N3, N3, N3))
        phid = y[2 + Ntot :].reshape((N3, N3, N3))
        xc = math.cos(q) ** 2
        dr = 1.0 + 2.0 * delta0 * math.exp(-xc / x_s)
        H = (ALPHA_SQRT / 3.0) * math.sin(2.0 * q)
        _, vp = V_p(phi)
        phat = np.fft.rfftn(phi)
        lap = np.fft.irfftn(-K2_3D * phat, s=(N3, N3, N3), axes=(0, 1, 2))
        inv_a2 = math.exp(-2.0 * ln_a)
        rho_grad = -0.5 * inv_a2 * float(np.mean(phi * lap))
        Q_bar = float(np.mean(phid**2)) + (2.0 / 3.0) * rho_grad
        return np.concatenate(
            [[H, ALPHA_SQRT * Q_bar / dr], phid.ravel(), (-3.0 * H * phid + inv_a2 * lap - vp).ravel()]
        )

    rows = []
    for amp in [1e-5, 1e-3, 1e-2]:
        phi0 = amp * (
            np.cos(2.0 * np.pi * X3 / L3)
            + np.sin(2.0 * np.pi * Y3 / L3)
            + np.cos(2.0 * np.pi * Z3 / L3)
            + 0.5 * np.sin(2.0 * np.pi * (X3 + Y3 - Z3) / L3)
        )
        lap0 = np.fft.irfftn(-K2_3D * np.fft.rfftn(phi0), s=(N3, N3, N3), axes=(0, 1, 2))
        rg0 = -0.5 * float(np.mean(phi0 * lap0))
        v0m = float(np.mean(V_p(phi0)[0]))
        rb0 = 1.0 + 2.0 * delta0 * x_s * (1.0 - math.exp(-1.0 / x_s))
        phd0 = np.full((N3, N3, N3), math.sqrt(2.0 * (rb0 - v0m - rg0)))

        sol = solve_ivp(
            rhs_3d,
            (0.0, 40.0),
            np.concatenate([[0.0, 0.0], phi0.ravel(), phd0.ravel()]),
            method="RK45",
            rtol=1e-7,
            atol=1e-9,
            t_eval=np.linspace(0.0, 40.0, 801),
        )
        require(sol.success, f"3D lattice failed at amp={amp}")

        # Use the same physical-time samples on every grid, independent of RK steps.
        max_constraint_error = 0.0
        max_Phi_all = 0.0
        max_drho_m_all = 0.0
        max_zeta_est_all = 0.0
        for ti in range(len(sol.t)):
            la_i = float(sol.y[0, ti])
            q_i = float(sol.y[1, ti])
            H_i = (ALPHA_SQRT / 3.0) * math.sin(2.0 * q_i)
            ph_i = sol.y[2 : 2 + Ntot, ti].reshape((N3, N3, N3))
            phd_i = sol.y[2 + Ntot :, ti].reshape((N3, N3, N3))
            phat_i = np.fft.rfftn(ph_i)
            gx = np.fft.irfftn(1j * KX * phat_i, s=(N3, N3, N3), axes=(0, 1, 2))
            gy = np.fft.irfftn(1j * KY * phat_i, s=(N3, N3, N3), axes=(0, 1, 2))
            gz = np.fft.irfftn(1j * KZ * phat_i, s=(N3, N3, N3), axes=(0, 1, 2))
            inv_a2_i = math.exp(-2.0 * la_i)
            v_loc, _ = V_p(ph_i)
            lap_i = np.fft.irfftn(-K2_3D * phat_i, s=(N3, N3, N3), axes=(0, 1, 2))
            rho_mean = float(np.mean(0.5 * phd_i**2 + v_loc - 0.5 * inv_a2_i * ph_i * lap_i))
            x_i = math.cos(q_i)**2
            rho_constraint = x_i - 2.0 * delta0 * x_s * math.expm1(-x_i / x_s)
            max_constraint_error = max(max_constraint_error, abs(rho_mean - rho_constraint))
            rho_loc = 0.5 * phd_i**2 + 0.5 * inv_a2_i * (gx**2 + gy**2 + gz**2) + v_loc
            d_phi_loc = ph_i - np.mean(ph_i)
            phid_bar = float(np.mean(phd_i))
            d_rho_m = comoving_density(rho_loc - np.mean(rho_loc), d_phi_loc, H_i, phid_bar)
            max_drho_m_all = max(max_drho_m_all, float(np.max(np.abs(d_rho_m))))
            max_zeta_est_all = max(
                max_zeta_est_all, float(np.max(np.abs(H_i * d_phi_loc / phid_bar)))
            )
            d_rho_hat = np.fft.rfftn(d_rho_m)
            Phi_hat = np.zeros_like(d_rho_hat)
            mask = K2_3D > 0
            Phi_hat[mask] = -d_rho_hat[mask] / (2.0 * inv_a2_i * K2_3D[mask])
            Phi_x = np.fft.irfftn(Phi_hat, s=(N3, N3, N3), axes=(0, 1, 2))
            max_Phi_all = max(max_Phi_all, float(np.max(np.abs(Phi_x))))

        nb = int(math.floor(sol.y[1, -1] / math.pi))
        ln_a_e = float(sol.y[0, -1])
        ph_e = sol.y[2 : 2 + Ntot, -1].reshape((N3, N3, N3))
        lap_e = np.fft.irfftn(-K2_3D * np.fft.rfftn(ph_e), s=(N3, N3, N3), axes=(0, 1, 2))
        rg_e = -0.5 * math.exp(-2.0 * ln_a_e) * float(np.mean(ph_e * lap_e))

        require(max_constraint_error < 1e-5, f"3D lattice constraint drift at N={N3}, amp={amp}: {max_constraint_error}")
        if amp <= 1e-3:
            require(nb >= 5)
            require(rg0 / rg_e > 50.0, f"3D rho_grad suppression < 50x at amp={amp}")
        if amp == 1e-5:
            require(max_drho_m_all < 2e-3, f"3D comoving density perturbation too large: {max_drho_m_all}")
            require(max_zeta_est_all < 1e-3, f"3D curvature estimate too large: {max_zeta_est_all}")
            require(max_Phi_all < 0.15, f"Poisson potential grew too large: {max_Phi_all}")

        regime = "smooth_3d_dilution" if rg_e < rg0 / 10.0 else "inhomogeneous_growth"
        if max_Phi_all < 0.15:
            poisson_note = (
                "Test-field Poisson estimate below the diagnostic threshold; no local metric backreaction."
            )
        elif regime == "smooth_3d_dilution":
            poisson_note = (
                "Scalar gradients are strongly diluted (smooth_3d_dilution), but diagnostic test-field "
                "Poisson estimate exceeds the perturbative threshold. No claim of metric stability."
            )
        else:
            poisson_note = (
                "Inhomogeneous growth; the linear Poisson diagnostic cannot determine gravitational collapse."
            )
        rows.append(
            {
                "init_amp": amp,
                "grid_points": Ntot,
                "max_lattice_constraint_error_3d": max_constraint_error,
                "bounces": nb,
                "ln_a_end": ln_a_e,
                "std_phi_init": float(np.std(phi0)),
                "std_phi_end": float(np.std(ph_e)),
                "rho_grad_init": rg0,
                "rho_grad_end": rg_e,
                "max_abs_delta_rho_comoving": max_drho_m_all,
                "max_abs_zeta_est": max_zeta_est_all,
                "max_abs_comoving_Poisson_Phi": max_Phi_all,
                "poisson_note": poisson_note,
                "regime": regime,
            }
        )
    return rows


def load_v2_spectrum(path: Path) -> tuple[dict, dict]:
    """Read the versioned V2 spectrum. Never substitute standalone calibration constants."""
    require(path.is_file(), f"Missing required V2 spectrum: {path}. Run v2_complete first.")
    artifact = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(artifact, dict) and artifact.get("model_status") ==
            "standalone_screened_lqc_cuscuton_v2_complete_not_NVG", "Unexpected V2 artifact")
    spectrum = artifact.get("section3_dynamic_2field_conversion")
    require(isinstance(spectrum, dict) and spectrum.get("spectrum_schema_version") == 2,
            "Missing or outdated V2 spectrum. Regenerate v2_complete.")
    require(spectrum.get("reference_q_over_pi") == 0.35 and
            spectrum.get("pivot_benchmark_E_b_GeV") == E_B_BENCH_GEV and
            spectrum.get("pivot_benchmark_T_reh_GeV") == T_REH_BENCH_GEV,
            "V2 and V3 pivot assumptions differ; regenerate V2")
    for key in ("fitted_n_s_adiabatic_R", "fitted_n_t", "reference_mode_k", "a_bounce_for_a_init_1"):
        value = spectrum.get(key)
        require(type(value) in (int, float) and math.isfinite(value) and value > 0, f"Invalid V2 {key}")
    modes = spectrum.get("modes")
    require(isinstance(modes, list) and len(modes) >= 2, "Missing V2 modes")
    for m in modes:
        require(isinstance(m, dict) and all(
            type(m.get(k)) in (int, float) and math.isfinite(m[k]) and m[k] > 0
            for k in ("k", "P_R", "P_tensor")
        ), "Invalid V2 mode")
    require(len({m["k"] for m in modes}) == len(modes), "Duplicate V2 wavenumbers")
    # Reconstruct the slopes independently of V2's polynomial fit.
    log_k = np.log([m["k"] for m in modes])
    centered = log_k - log_k.mean()
    for power, tilt, offset in (("P_R", "fitted_n_s_adiabatic_R", 1.0), ("P_tensor", "fitted_n_t", 0.0)):
        log_p = np.log([m[power] for m in modes])
        slope = np.dot(centered, log_p - log_p.mean()) / np.dot(centered, centered)
        require(math.isclose(spectrum[tilt], offset + slope, rel_tol=1e-10), f"Inconsistent V2 {tilt}")
    anchor = min(modes, key=lambda m: abs(m["k"] - 0.01))
    require(anchor["k"] == spectrum["reference_mode_k"], "V2 reference mode does not match spectrum")
    return spectrum, anchor


def section3_physical_scale_and_khronometric_window() -> dict:
    """Compute a conditional scale window, not an observational likelihood."""
    spectrum, anchor = load_v2_spectrum(resolve_input_json(V2_JSON))
    a_b = spectrum["a_bounce_for_a_init_1"]
    rho_c_over_Mpl4 = A_S_PLANCK / anchor["P_R"]
    E_b_GeV = (rho_c_over_Mpl4**0.25) * M_PL_GEV
    H_b_GeV = math.sqrt(rho_c_over_Mpl4 / 12.0) * M_PL_GEV
    piv = compute_cmb_pivot_efolds(E_B_BENCH_GEV, T_REH_BENCH_GEV, k_num=anchor["k"], a_b=a_b)
    cmb_scale = extrapolate_cmb_observables(
        anchor["P_R"], anchor["P_tensor"], n_s=spectrum["fitted_n_s_adiabatic_R"],
        n_t=spectrum["fitted_n_t"], dN_pivot=piv["dN_pivot"]
    )
    v2_cmb = spectrum.get("cmb_pivot_extrapolation")
    for key, value in cmb_scale.items():
        require(isinstance(v2_cmb, dict) and type(v2_cmb.get(key)) in (int, float)
                and math.isclose(v2_cmb[key], value, rel_tol=1e-10),
                f"Inconsistent V2/V3 pivot result: {key}")

    alpha_H_pulsar_max = 1e-7
    grb_lower_assumed_GeV = 1e11
    M_star_max_GeV = M_STAR_MAX_GEV
    require(math.isclose(M_star_max_GeV, math.sqrt(alpha_H_pulsar_max) * M_PL_GEV))
    require(H_b_GeV < M_star_max_GeV, "UV semiclassical window closed!")
    require(cmb_scale["H_b_cmb_GeV"] < M_star_max_GeV, "CMB-pivot UV semiclassical window closed!")

    candidates = []
    for M_star_GeV in [1e12, 3e14, 1e16]:
        alpha_min = (M_star_GeV / M_PL_GEV) ** 2
        passes_pulsar_sc = alpha_min < alpha_H_pulsar_max
        passes_semiclassical = M_star_GeV > H_b_GeV
        passes_grb_floor = M_star_GeV >= grb_lower_assumed_GeV
        candidates.append(
            {
                "M_star_GeV": M_star_GeV,
                "min_alpha_H_for_perturbativity": alpha_min,
                "pulsar_PPN_upper_bound_alpha_H": alpha_H_pulsar_max,
                "passes_pulsar_plus_strong_coupling": passes_pulsar_sc,
                "above_bounce_Hubble_H_b": passes_semiclassical,
                "above_assumed_GRB_floor": passes_grb_floor,
                "passes_conditional_scale_test": passes_pulsar_sc and passes_semiclassical and passes_grb_floor,
            }
        )

    require([c["passes_conditional_scale_test"] for c in candidates] == [False, True, False])

    return {
        "Planck_2018_A_s": A_S_PLANCK,
        "source_spectrum": {
            "artifact": V2_JSON.name,
            "spectrum_schema_version": spectrum["spectrum_schema_version"],
            "k": anchor["k"],
            "a_bounce_for_a_init_1": a_b,
            "unit_scale_P_R": anchor["P_R"],
        },
        "rho_c_over_M_Pl_4": rho_c_over_Mpl4,
        "bounce_energy_scale_E_b_GeV": E_b_GeV,
        "bounce_Hubble_H_b_GeV": H_b_GeV,
        "cmb_pivot_extrapolated_scale": cmb_scale,
        "khronometric_observational_bounds": {
            "assumptions": {
                "luminal_tensor_speed": "beta_H = 0; GW170817 not fitted",
                "GRB_090510_floor_GeV": grb_lower_assumed_GeV,
                "pulsar_PPN_alpha_H_max": alpha_H_pulsar_max,
                "perturbativity": "(M_star / M_Pl)^2 < alpha_H",
            },
            "not_tested": "BBN expansion, nuclear abundances and the GW integral are not evaluated by V3.",
            "derived_M_star_upper_GeV": M_star_max_GeV,
            "conditional_UV_window_GeV": [max(grb_lower_assumed_GeV, H_b_GeV), M_star_max_GeV],
            "conditional_CMB_window_GeV": [max(grb_lower_assumed_GeV, cmb_scale["H_b_cmb_GeV"]), M_star_max_GeV],
        },
        "M_star_benchmarks": candidates,
    }


def main() -> None:
    s3 = section3_physical_scale_and_khronometric_window()
    s1 = section1_nonlinear_fnl_local()
    s2 = section2_3d_lattice_and_poisson()
    coarse = section2_3d_lattice_and_poisson(12)
    for low, high in zip(coarse, s2):
        require(low["regime"] == high["regime"], "3D regime is grid dependent")
        if high["init_amp"] <= 1e-3:
            for key in ("rho_grad_end", "max_abs_comoving_Poisson_Phi"):
                require(math.isclose(low[key], high[key], rel_tol=0.01),
                        f"Small-amplitude 3D grid inconsistency in {key}")

    payload = {
        "model_status": "standalone_screened_lqc_cuscuton_v3_observables_not_NVG",
        "section1_nonlinear_fnl_local": s1,
        "section2_3d_lattice_and_poisson": s2,
        "section2_resolution_check_N12": coarse,
        "section3_physical_scale_and_khronometric_window": s3,
        "honest_remaining_boundary": [
            "3+1D lattice uses spatially averaged FLRW scale factor backreaction; local relativistic Poisson Phi(x,t) is evaluated diagnostically rather than solving full 3+1D BSSN Einstein equations.",
            "The scale checks do not establish a UV completion.",
            "Bounce density rho_c is calibrated to A_s, not derived from legacy NVG; CMB extrapolation assumes constant tilts.",
        ],
    }
    out_json = resolve_out_json(OUT_JSON)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    print("=== 1. NONLINEAR delta-N f_NL^local ESTIMATE ===")
    for row in s1["A_turn_scan"]:
        print(f"  A_turn={row['A_turn']:.2f}: f_NL^local = {row['f_NL_local']:+.4f} (Planck: -0.9 +/- 5.1)")
    print(f"  Step convergence |f_NL(1e-4) - f_NL(5e-5)| = {s1['primary_A_turn_0p80_convergence_diff']:.4e}")

    print("\n=== 2. 3+1D LATTICE (16^3; 12^3 control in JSON) + POISSON DIAGNOSTIC ===")
    for r in s2:
        print(
            f"  3D amp={r['init_amp']:6.0e}: bounces={r['bounces']}, ln_a={r['ln_a_end']:.2f}, "
            f"rho_grad: {r['rho_grad_init']:.2e}->{r['rho_grad_end']:.2e}, "
            f"max|dr_m|={r['max_abs_delta_rho_comoving']:.2e}, max|z_est|={r['max_abs_zeta_est']:.2e}, "
            f"max|Phi|={r['max_abs_comoving_Poisson_Phi']:.3e} ({r['regime']})"
        )

    print("\n=== 3. GUT BOUNCE SCALE & KHRONOMETRIC WINDOW ===")
    print(f"  E_b(k={s3['source_spectrum']['k']:.8f}) = {s3['bounce_energy_scale_E_b_GeV']:.3e} GeV, H_b = {s3['bounce_Hubble_H_b_GeV']:.3e} GeV")
    print(f"  E_b(k_CMB)  = {s3['cmb_pivot_extrapolated_scale']['E_b_cmb_GeV']:.3e} GeV, H_b(k_CMB) = {s3['cmb_pivot_extrapolated_scale']['H_b_cmb_GeV']:.3e} GeV")
    for c in s3["M_star_benchmarks"]:
        print(f"  M_*={c['M_star_GeV']:.1e} GeV: alpha_H > {c['min_alpha_H_for_perturbativity']:.2e}, "
              f"conditional scale test={c['passes_conditional_scale_test']}")
    print(f"\nSaved JSON -> {out_json}")


if __name__ == "__main__":
    main()
